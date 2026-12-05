"""Parameter sweep for Li-Brown and RDNet preprocessing, scored with frozen SAM3.

Development data: the self-collected57 release (selection on the 41 road frames).
Confirmation data: ACDC night/val106 (only the few selected settings).

Everything is resumable: every (dataset, setting, frame) result is a small file,
and finished files are never recomputed. Usage:

    .venv/bin/python -m mutual.reflection_tuning all        # whole pipeline
    .venv/bin/python -m mutual.reflection_tuning smoke      # 3 frames, few settings
    .venv/bin/python -m mutual.reflection_tuning report     # rescore from saved counts
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import csv
import gc
import itertools
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from evaluation.semantic import project_labels, merge_predictions, confusion_counts, scores_from_confusion
from sam3_baseline.categories import TREE_PROMPTS
from sam3_baseline.common import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'mutual/configs/reflection_tuning.json'
OUT = ROOT / 'outputs/mutual/reflection_tuning'
PUBLIC = ROOT / 'mutual/results/reflection_tuning'
MODEL_DIR = ROOT / os.environ.get('SAM3_MODEL_DIR', 'models/sam3')
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float64)
ROAD = 'road_windshield'


def log(message):
    line = f'[{datetime.now():%H:%M:%S}] {message}'
    print(line, flush=True)
    with (OUT / 'run.log').open('a') as stream:
        stream.write(line + '\n')


# ---------------------------------------------------------------- datasets

class Dataset:
    def __init__(self, key, limit=None):
        settings = read_json(ROOT / CONFIG)
        self.key = key
        self.run = ROOT / settings['source_runs'][key]
        record = read_json(self.run / 'summary.json')
        self.sam_config = record['config']
        self.threshold = self.sam_config['display_threshold']
        frames = record['selection']['frames']
        if key == 'self57':
            self.names = dict(enumerate(TREE_PROMPTS, 1))
            targets = {t['frame']: t for t in record['targets']}
            self.frames = [{'id': f['id'], 'rgb': ROOT / f['rgb'], 'group': f['scene_type'], 'clip': f['sequence'],
                            'target': self.run / targets[f['id']]['file'],
                            'target_sha256': targets[f['id']]['sha256']} for f in frames]
        else:
            from mutual.acdc_benchmark import NAMES
            self.names = dict(NAMES)
            self.frames = [{'id': f['id'], 'rgb': ROOT / f['rgb'], 'group': 'acdc_val106', 'clip': f['sequence'],
                            'target': ROOT / f['labelTrainIds'], 'target_sha256': f['labelTrainIds_sha256']}
                           for f in frames]
        if limit:
            # first frame of each clip, for a quick smoke run
            seen, chosen = set(), []
            for f in self.frames:
                if f['clip'] not in seen:
                    seen.add(f['clip']); chosen.append(f)
            self.frames = chosen[:limit]
        self.prompts = [self.names[c] for c in sorted(self.names)]
        self._targets = {}

    def rgb(self, frame):
        with Image.open(frame['rgb']) as im:
            return np.asarray(im.convert('RGB'), dtype=np.float32) / np.float32(255)

    def target(self, frame):
        if frame['id'] not in self._targets:
            if sha256(frame['target']) != frame['target_sha256']:
                raise ValueError(f'Target changed: {frame["target"]}')
            with Image.open(frame['target']) as im:
                labels = np.asarray(im)
            if self.key == 'self57':
                self._targets[frame['id']] = project_labels(labels, {c: c for c in self.names}, range(6))
            else:
                from mutual.acdc_benchmark import project_target
                self._targets[frame['id']] = project_target(labels)
        return self._targets[frame['id']]


# ---------------------------------------------------------------- settings

def setting_id(spec):
    m = spec['method']
    if m == 'original':
        return 'original'
    if m == 'li_brown':
        return (f"lb_lam{spec['lam']:g}_thr{spec['thr']:g}_it{spec['iterations']}"
                f"_s{spec['strength']:g}_g{spec['gain']}")
    if m == 'rdnet':
        return f"rd_sc{spec['scale']:g}_s{spec['strength']:g}_g{spec['gain']}"
    if m == 'compose':
        return f"cmp_{spec['order']}_{setting_id(spec['reflection'])}"
    raise ValueError(m)


def lb(lam, thr, strength, iterations=3, gain='none'):
    return {'method': 'li_brown', 'lam': float(lam), 'thr': float(thr), 'iterations': int(iterations),
            'strength': float(strength), 'gain': gain}


def rd(scale, strength, gain='none'):
    return {'method': 'rdnet', 'scale': float(scale), 'strength': float(strength), 'gain': gain}


OFFICIAL = {'lb_half': lb(50, .05, .5), 'lb_full': lb(50, .05, 1.), 'reflection_ai': rd(1., 1.)}


def cache_path(dataset, kind, key, frame_id):
    return OUT / 'cache' / dataset.key / kind / key / f'{frame_id}.npy'


def sep_key(spec):
    return f"lam{spec['lam']:g}_thr{spec['thr']:g}_it{spec['iterations']}"


def _separate_job(args):
    rgb_path, target, lam, thr, iterations = args
    if Path(target).exists():
        return 0.
    import numpy as np
    from gary.reflection.li_brown import separate
    with Image.open(rgb_path) as im:
        rgb = np.asarray(im.convert('RGB'), dtype=np.float32) / np.float32(255)
    tick = time.perf_counter()
    background, _, _ = separate(rgb, {'lam': lam, 'thr': thr, 'iterations': iterations})
    seconds = time.perf_counter() - tick
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + '.tmp.npy')
    np.save(tmp, background.astype(np.float32))
    tmp.replace(target)
    return seconds


def precompute_separations(dataset, specs, workers=14):
    jobs = {}
    for spec in specs:
        if spec['method'] != 'li_brown':
            continue
        for f in dataset.frames:
            target = cache_path(dataset, 'li_brown', sep_key(spec), f['id'])
            if not target.exists():
                jobs[str(target)] = (str(f['rgb']), str(target), spec['lam'], spec['thr'], spec['iterations'])
    if not jobs:
        return
    log(f'{dataset.key}: computing {len(jobs)} Li-Brown separations on {workers} CPU workers')
    tick = time.time()
    with ProcessPoolExecutor(workers) as pool:
        seconds = list(pool.map(_separate_job, jobs.values(), chunksize=4))
    log(f'{dataset.key}: separations done in {time.time()-tick:.0f}s (mean {np.mean(seconds):.2f}s/image)')


def precompute_rdnet(dataset, scales, device='cuda'):
    missing = [(s, f) for s in scales for f in dataset.frames
               if not cache_path(dataset, 'rdnet', f'sc{s:g}', f['id']).exists()]
    if not missing:
        return
    import torch
    import torch.nn.functional as F
    from gary.reflection.ai import ReflectionAI
    log(f'{dataset.key}: RDNet on {len(missing)} (scale, frame) pairs')
    model = ReflectionAI(ROOT, device)
    tick = time.time()
    try:
        for scale, frame in missing:
            rgb = dataset.rgb(frame)
            h, w = rgb.shape[:2]
            if scale == 1.0:
                estimate, _ = model.enhance(rgb)
            else:
                x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
                size = (max(64, round(h * scale)), max(64, round(w * scale)))
                small = F.interpolate(x, size=size, mode='area')
                small_np = small[0].permute(1, 2, 0).contiguous().numpy().clip(0, 1).astype(np.float32)
                out_small, _ = model.enhance(small_np)
                residual = torch.from_numpy(out_small - small_np).permute(2, 0, 1).unsqueeze(0)
                residual = F.interpolate(residual, size=(h, w), mode='bilinear', align_corners=False)
                estimate = np.clip(rgb + residual[0].permute(1, 2, 0).numpy(), 0, 1).astype(np.float32)
            target = cache_path(dataset, 'rdnet', f'sc{scale:g}', frame['id'])
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(target) + '.tmp.npy')
            np.save(tmp, estimate)
            tmp.replace(target)
    finally:
        model.release(); del model; gc.collect(); torch.cuda.empty_cache()
    log(f'{dataset.key}: RDNet done in {time.time()-tick:.0f}s')


def make_input(dataset, spec, frame):
    rgb = dataset.rgb(frame)
    if spec['method'] == 'original':
        return rgb
    if spec['method'] == 'compose':
        with Image.open(cache_path(dataset, 'compose', setting_id(spec), frame['id']).with_suffix('.png')) as im:
            return np.asarray(im, dtype=np.float32) / np.float32(255)
    if spec['method'] == 'li_brown':
        estimate = np.load(cache_path(dataset, 'li_brown', sep_key(spec), frame['id']))
    else:
        estimate = np.load(cache_path(dataset, 'rdnet', f"sc{spec['scale']:g}", frame['id']))
    s = np.float32(spec['strength'])
    out = np.clip((1 - s) * rgb + s * estimate, 0, 1)
    if spec['gain'] == 'match_luma':
        ratio = float((rgb.astype(np.float64) @ LUMA).mean()) / max(float((out.astype(np.float64) @ LUMA).mean()), 1e-6)
        out = np.clip(out * np.float32(ratio), 0, 1)
    elif spec['gain'] != 'none':
        raise ValueError(spec['gain'])
    return out.astype(np.float32)


# ---------------------------------------------------------------- composition (issue #6 extension)

ORDERS = {'ER': 'exposure_then_reflection', 'RE': 'reflection_then_exposure'}


def cmp(order, reflection):
    return {'method': 'compose', 'order': order, 'reflection': reflection}


def _u8(x):
    return np.rint(np.asarray(x, np.float32) * 255).clip(0, 255).astype(np.uint8)


def _exposure_b(x):
    from yun_tong.exposure.classical import enhance_with_diagnostics
    config = next(b['config'] for b in read_json(ROOT / 'yun_tong/configs/classical_pilot.json')['branches']
                  if b['id'] == 'b_local')
    return enhance_with_diagnostics(x, config)[0]


def _reflect(x, spec, model=None):
    """One reflection stage on the actual predecessor image (re-estimated, never cached)."""
    from gary.reflection.li_brown import separate, blend
    if spec['method'] == 'li_brown':
        background, _, _ = separate(x, {'lam': spec['lam'], 'thr': spec['thr'], 'iterations': spec['iterations']})
        out = blend(x, background, spec['strength'])
    else:
        import torch
        import torch.nn.functional as F
        h, w = x.shape[:2]
        if spec['scale'] == 1.0:
            estimate, _ = model.enhance(x)
        else:
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)
            size = (max(64, round(h * spec['scale'])), max(64, round(w * spec['scale'])))
            small = F.interpolate(t, size=size, mode='area')[0].permute(1, 2, 0).contiguous().numpy()
            small = small.clip(0, 1).astype(np.float32)
            out_small, _ = model.enhance(small)
            residual = torch.from_numpy(out_small - small).permute(2, 0, 1).unsqueeze(0)
            residual = F.interpolate(residual, size=(h, w), mode='bilinear', align_corners=False)
            estimate = np.clip(x + residual[0].permute(1, 2, 0).numpy(), 0, 1).astype(np.float32)
        s = np.float32(spec['strength'])
        out = np.clip((1 - s) * x + s * estimate, 0, 1)
    if spec['gain'] != 'none':
        raise ValueError('composition uses gain=none')
    return out.astype(np.float32)


def _compose_frame(rgb, spec, model=None):
    first, second = ((_exposure_b, lambda x: _reflect(x, spec['reflection'], model)) if spec['order'] == 'ER'
                     else (lambda x: _reflect(x, spec['reflection'], model), _exposure_b))
    stage1 = _u8(first(rgb))
    return _u8(second(stage1.astype(np.float32) / np.float32(255)))


def _compose_job(args):
    rgb_path, target, spec = args
    if Path(target).exists():
        return
    with Image.open(rgb_path) as im:
        rgb = np.asarray(im.convert('RGB'), dtype=np.float32) / np.float32(255)
    out = _compose_frame(rgb, spec)
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(target) + '.tmp.png')
    Image.fromarray(out).save(tmp, format='PNG'); tmp.replace(target)


def precompute_compose(dataset, specs, workers=14, device='cuda'):
    def target(spec, f):
        return cache_path(dataset, 'compose', setting_id(spec), f['id']).with_suffix('.png')
    cpu = [(str(f['rgb']), str(target(s, f)), s) for s in specs if s['reflection']['method'] == 'li_brown'
           for f in dataset.frames if not target(s, f).exists()]
    if cpu:
        log(f'{dataset.key}: composing {len(cpu)} Li-Brown inputs on {workers} CPU workers')
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_compose_job, cpu, chunksize=2))
    gpu = [(s, f) for s in specs if s['reflection']['method'] == 'rdnet' for f in dataset.frames
           if not target(s, f).exists()]
    if gpu:
        import torch
        from gary.reflection.ai import ReflectionAI
        log(f'{dataset.key}: composing {len(gpu)} RDNet inputs')
        model = ReflectionAI(ROOT, device)
        try:
            for spec, f in gpu:
                out = _compose_frame(dataset.rgb(f), spec, model)
                path = target(spec, f); path.parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(str(path) + '.tmp.png')
                Image.fromarray(out).save(tmp, format='PNG'); tmp.replace(path)
        finally:
            model.release(); del model; gc.collect(); torch.cuda.empty_cache()
    log(f'{dataset.key}: composed inputs ready')


def compose_specs():
    tuned_lb = lb(1000, .1, .75, iterations=1)
    tuned_rd = rd(.875, .5)
    return [cmp(o, r) for r in (OFFICIAL['lb_half'], tuned_lb, tuned_rd) for o in ('ER', 'RE')]


def check_compose_against_official(dataset):
    """The official-parameter compositions must match notebook 06's composed inputs pixel for pixel."""
    name = 'self_collected57' if dataset.key == 'self57' else dataset.key
    pointer = ROOT / 'outputs/mutual/combined/full' / name / 'latest_run.json'
    if not pointer.exists():
        return None
    run = ROOT / read_json(pointer).get('run', read_json(pointer).get('run_directory', ''))
    report = {}
    for order, branch in ORDERS.items():
        spec = cmp(order, OFFICIAL['lb_half'])
        identical = 0
        for f in dataset.frames:
            with Image.open(run / 'inputs' / f"{f['id']}__{branch}.png") as im:
                official = np.asarray(im)
            with Image.open(cache_path(dataset, 'compose', setting_id(spec), f['id']).with_suffix('.png')) as im:
                ours = np.asarray(im)
            identical += int(np.array_equal(official, ours))
        report[branch] = {'identical_inputs': identical, 'frames': len(dataset.frames)}
        log(f'compose check {dataset.key} {branch}: {identical}/{len(dataset.frames)} inputs identical to notebook 06')
    return report


def compose_report(datasets):
    out = {}
    for d in datasets:
        base = score_setting(d, 'original')
        groups = [ROAD, 'helicopter_demo'] if d.key == 'self57' else ['acdc_val106']
        rows = {}
        for spec in [{'method': 'original'}, OFFICIAL['lb_half'], lb(1000, .1, .75, iterations=1), rd(.875, .5),
                     *compose_specs()]:
            sid = setting_id(spec)
            if load_counts(d, sid) is None:
                continue
            s = score_setting(d, sid)
            rows[sid] = {g: {'mIoU': s[g]['mIoU'] * 100, 'delta_pp': (s[g]['mIoU'] - base[g]['mIoU']) * 100,
                             'per_class_IoU': {n: None if v['IoU'] is None else v['IoU'] * 100
                                               for n, v in s[g]['per_class'].items()}} for g in groups}
        out[d.key] = {'settings': rows, 'official_input_check': check_compose_against_official(d)}
    PUBLIC.mkdir(parents=True, exist_ok=True)
    write_json(PUBLIC / 'compose_summary.json', out)
    return out


# ---------------------------------------------------------------- SAM

class Segmenter:
    def __init__(self, dataset, device='cuda'):
        import torch
        from transformers.utils import logging as hf_logging
        from sam3_baseline.model import Sam3Segmenter
        from sam3_baseline.categories import PROMPTS, LABEL_SCHEMA
        hf_logging.set_verbosity_error()
        torch.set_num_threads(4)
        base = {**dataset.sam_config, 'prompts': PROMPTS, 'label_schema': LABEL_SCHEMA}
        self.sam = Sam3Segmenter(MODEL_DIR, base, device)
        self.torch, self.device = torch, device
        self.text = {}
        for prompt in dataset.prompts:
            self.text[prompt] = self.sam.processor(text=prompt, return_tensors='pt').to(device)
        # Only candidates at or above the display threshold can enter the semantic map.
        self.post = {**dataset.sam_config, 'candidate_threshold': dataset.threshold}

    def segment(self, dataset, image_uint8):
        from sam3_baseline.model import postprocess_chunks
        torch = self.torch
        image = Image.fromarray(image_uint8)
        h, w = image_uint8.shape[:2]
        prediction = np.zeros((h, w), np.uint8)
        best = np.full((h, w), -np.inf, np.float32)
        accepted = {}
        with torch.inference_mode():
            pixels = self.sam.processor(images=image, return_tensors='pt').to(self.device)
            vision = self.sam.model.get_vision_features(pixel_values=pixels['pixel_values'])
            for category in sorted(dataset.names):
                prompt = dataset.names[category]
                text = self.text[prompt]
                outputs = self.sam.model(vision_embeds=vision, input_ids=text['input_ids'],
                                         attention_mask=text['attention_mask'])
                count = 0
                for masks, _, scores in postprocess_chunks(self.sam.processor, outputs, h, w, self.post):
                    merge_predictions(prediction, best, masks, scores.astype(np.float32), category, dataset.threshold)
                    count += int((scores >= dataset.threshold).sum())
                accepted[prompt] = count
                del outputs
            del vision, pixels
        return prediction, accepted

    def release(self):
        self.sam = None; gc.collect(); self.torch.cuda.empty_cache()


def result_dir(dataset, sid):
    return OUT / 'results' / dataset.key / sid


def evaluate(dataset, segmenter, specs, label=''):
    total = len(specs)
    for index, spec in enumerate(specs, 1):
        sid = setting_id(spec)
        folder = result_dir(dataset, sid)
        todo = [f for f in dataset.frames if not (folder / f"{f['id']}.json").exists()]
        if not todo:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / 'setting.json', spec)
        tick = time.time()
        for frame in todo:
            x = make_input(dataset, spec, frame)
            image = np.rint(x * 255).clip(0, 255).astype(np.uint8)
            prediction, accepted = segmenter.segment(dataset, image)
            target, valid = dataset.target(frame)
            counts = confusion_counts(prediction, target, valid, len(dataset.names))
            Image.fromarray(prediction).save(folder / f"{frame['id']}.png")
            write_json(folder / f"{frame['id']}.json", {'confusion_matrix': counts.tolist(), 'accepted': accepted,
                       'input_mean': float(x.mean()), 'input_mean_abs_change': float(np.abs(x - dataset.rgb(frame)).mean())})
        score = score_setting(dataset, sid)
        road = score.get(ROAD, score.get('acdc_val106'))
        log(f'{label} {dataset.key} [{index}/{total}] {sid}: {road["mIoU"]*100:.2f} mIoU '
            f'({time.time()-tick:.0f}s, {len(todo)} frames)')


# ---------------------------------------------------------------- scoring

def load_counts(dataset, sid):
    folder = result_dir(dataset, sid)
    out = {}
    for f in dataset.frames:
        path = folder / f"{f['id']}.json"
        if not path.exists():
            return None
        out[f['id']] = np.asarray(read_json(path)['confusion_matrix'], np.int64)
    return out


def pooled(dataset, counts, frame_filter):
    size = len(dataset.names) + 1
    total = np.zeros((size, size), np.int64)
    for f in dataset.frames:
        if frame_filter(f):
            total += counts[f['id']]
    return total


def score_setting(dataset, sid):
    counts = load_counts(dataset, sid)
    groups = sorted({f['group'] for f in dataset.frames})
    result = {g: scores_from_confusion(pooled(dataset, counts, lambda f, g=g: f['group'] == g), dataset.names)
              for g in groups}
    if dataset.key == 'self57':
        result['all57'] = scores_from_confusion(pooled(dataset, counts, lambda f: True), dataset.names)
    return result


def completed(dataset):
    base = OUT / 'results' / dataset.key
    if not base.exists():
        return {}
    out = {}
    for folder in sorted(base.iterdir()):
        if (folder / 'setting.json').exists() and load_counts(dataset, folder.name) is not None:
            out[folder.name] = read_json(folder / 'setting.json')
    return out


def road_miou(dataset, sid):
    return score_setting(dataset, sid)[ROAD]['mIoU']


def loco(dataset, candidates):
    """Leave-one-road-clip-out: choose on 4 clips, score on the held-out one, pool held-out counts."""
    counts = {sid: load_counts(dataset, sid) for sid in candidates}
    clips = sorted({f['clip'] for f in dataset.frames if f['group'] == ROAD})
    size = len(dataset.names) + 1
    held = np.zeros((size, size), np.int64)
    choices = {}
    for clip in clips:
        def train(f, clip=clip): return f['group'] == ROAD and f['clip'] != clip
        def test(f, clip=clip): return f['group'] == ROAD and f['clip'] == clip
        best = max(candidates, key=lambda sid: (scores_from_confusion(pooled(dataset, counts[sid], train),
                                                                      dataset.names)['mIoU'], sid == 'original'))
        choices[clip] = best
        held += pooled(dataset, counts[best], test)
    return scores_from_confusion(held, dataset.names)['mIoU'], choices


# ---------------------------------------------------------------- plan

def stage1(settings):
    a, b = settings['li_brown_stage1'], settings['rdnet_stage1']
    specs = [lb(l, t, s, i, g) for l, t, i, s, g in itertools.product(a['lam'], a['thr'], a['iterations'],
                                                                         a['strength'], a['gain'])]
    rdnet = [rd(sc, s, g) for sc, s, g in itertools.product(b['scale'], b['strength'], b['gain'])]
    return rdnet + specs  # RDNet first: fewer settings, so both families have results early


def stage2(dataset, settings):
    done = completed(dataset)
    scores = {sid: road_miou(dataset, sid) for sid in done}
    specs = []
    # Li-Brown: rank separations by their best stage-1 strength
    lbs = {sid: s for sid, s in done.items() if s['method'] == 'li_brown' and s['gain'] == 'none'
           and s['iterations'] == 3}
    by_sep = defaultdict(list)
    for sid, s in lbs.items():
        by_sep[sep_key(s)].append((scores[sid], s))
    ranked = sorted(by_sep.values(), key=lambda rows: -max(r[0] for r in rows))
    cfg = settings['li_brown_stage2']
    for rows in ranked[:cfg['top_separations']]:
        best = max(rows, key=lambda r: r[0])[1]
        for strength in cfg['extra_strengths']:
            specs.append(lb(best['lam'], best['thr'], strength))
        specs.append(lb(best['lam'], best['thr'], best['strength'], gain=cfg['gain']))
        specs.append(lb(best['lam'], best['thr'], 1.0, gain=cfg['gain']))
    for rows in ranked[:cfg['iterations_for_top']]:
        top = max(rows, key=lambda r: r[0])[1]
        for iterations in cfg['iterations']:
            if iterations != 3:
                specs.append(lb(top['lam'], top['thr'], top['strength'], iterations))
    # RDNet: neighbour scales at the best strength, then brightness matching
    rds = {sid: s for sid, s in done.items() if s['method'] == 'rdnet' and s['gain'] == 'none'}
    if rds:
        best = done[max(rds, key=lambda sid: scores[sid])]
        grid = settings['rdnet_scales_precomputed']
        i = grid.index(best['scale'])
        for j in (i - 1, i + 1):
            if 0 <= j < len(grid):
                specs.append(rd(grid[j], best['strength']))
        specs.append(rd(best['scale'], best['strength'], settings['rdnet_stage2']['gain']))
        specs.append(rd(best['scale'], 1.0, settings['rdnet_stage2']['gain']))
    unique = {}
    for s in specs:
        unique.setdefault(setting_id(s), s)
    return [s for sid, s in unique.items() if sid not in done]


def best_of(dataset, method):
    done = completed(dataset)
    candidates = [sid for sid, s in done.items() if s['method'] == method]
    return done[max(candidates, key=lambda sid: road_miou(dataset, sid))]


# ---------------------------------------------------------------- validation

def validate(dataset, segmenter):
    """Feature reuse + thresholded post-processing must reproduce the official semantic maps."""
    checks = [('original', {'method': 'original'}), *OFFICIAL.items()]
    report = {}
    for branch, spec in checks:
        evaluate(dataset, segmenter, [spec], 'validate')
        same, pixels, frames_equal = 0, 0, 0
        for f in dataset.frames:
            with Image.open(dataset.run / 'semantic' / f"{f['id']}__{branch}.png") as im:
                official = np.asarray(im)
            with Image.open(result_dir(dataset, setting_id(spec)) / f"{f['id']}.png") as im:
                ours = np.asarray(im)
            same += int((official == ours).sum()); pixels += official.size
            frames_equal += int(np.array_equal(official, ours))
        report[branch] = {'pixel_agreement': same / pixels, 'identical_frames': frames_equal,
                          'frames': len(dataset.frames)}
        log(f'validate {dataset.key} {branch}: {frames_equal}/{len(dataset.frames)} frames identical, '
            f'pixel agreement {same/pixels*100:.4f}%')
    write_json(OUT / f'validation_{dataset.key}.json', report)
    if report['original']['pixel_agreement'] < 0.999:
        raise RuntimeError('Feature-reuse SAM path does not reproduce the official Original predictions')
    return report


# ---------------------------------------------------------------- report

def write_report(self57, acdc=None):
    PUBLIC.mkdir(parents=True, exist_ok=True)
    done = completed(self57)
    base = score_setting(self57, 'original')
    rows = []
    for sid, spec in done.items():
        s = score_setting(self57, sid)
        row = {'setting': sid, 'method': spec['method'],
               **{k: spec.get(k) for k in ('lam', 'thr', 'iterations', 'scale', 'strength', 'gain')},
               'road_mIoU': s[ROAD]['mIoU'] * 100, 'road_delta_pp': (s[ROAD]['mIoU'] - base[ROAD]['mIoU']) * 100,
               **{f'road_{n}_IoU': (v['IoU'] or 0) * 100 for n, v in s[ROAD]['per_class'].items()},
               'heli_building_IoU': (s['helicopter_demo']['per_class']['building']['IoU'] or 0) * 100,
               'all57_mIoU': s['all57']['mIoU'] * 100}
        for clip in sorted({f['clip'] for f in self57.frames if f['group'] == ROAD}):
            counts = load_counts(self57, sid)
            row[f'clip_{clip}'] = scores_from_confusion(pooled(self57, counts, lambda f, c=clip: f['clip'] == c),
                                                       self57.names)['mIoU'] * 100
        rows.append(row)
    rows.sort(key=lambda r: -r['road_mIoU'])
    with (PUBLIC / 'self57_all_settings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    honest = {}
    for family, methods in [('li_brown', {'li_brown'}), ('rdnet', {'rdnet'}), ('any', {'li_brown', 'rdnet'})]:
        cands = ['original', *[sid for sid, s in done.items() if s['method'] in methods]]
        value, choices = loco(self57, cands)
        honest[family] = {'loco_mIoU': value * 100, 'delta_pp': (value - base[ROAD]['mIoU']) * 100,
                          'choices': choices}
    summary = {'original_road_mIoU': base[ROAD]['mIoU'] * 100, 'settings_evaluated': len(done),
               'best': {m: next(r for r in rows if r['method'] == m) for m in ('li_brown', 'rdnet')},
               'official': {k: next(r for r in rows if r['setting'] == setting_id(v)) for k, v in OFFICIAL.items()},
               'leave_one_clip_out': honest}
    if acdc is not None:
        a_done = completed(acdc)
        a_base = score_setting(acdc, 'original')['acdc_val106']['mIoU']
        summary['acdc_val106'] = {sid: {'mIoU': score_setting(acdc, sid)['acdc_val106']['mIoU'] * 100,
                                        'delta_pp': (score_setting(acdc, sid)['acdc_val106']['mIoU'] - a_base) * 100}
                                  for sid in a_done}
    write_json(PUBLIC / 'summary.json', summary)
    log('report: ' + json.dumps({k: summary[k] for k in ('original_road_mIoU', 'leave_one_clip_out')}, default=str))
    return summary


# ---------------------------------------------------------------- main

def main(mode):
    OUT.mkdir(parents=True, exist_ok=True)
    settings = read_json(ROOT / CONFIG)
    if mode == 'compose':
        datasets = [Dataset('self57'), Dataset('acdc_val106')]
        specs = compose_specs()
        for d in datasets:
            precompute_compose(d, specs)
            seg = Segmenter(d)
            evaluate(d, seg, specs, 'compose')
            seg.release(); del seg
        compose_report(datasets)
        log('COMPOSE DONE')
        return
    if mode == 'report':
        write_report(Dataset('self57'), Dataset('acdc_val106') if (OUT / 'results/acdc_val106').exists() else None)
        return
    smoke = mode == 'smoke'
    self57 = Dataset('self57', limit=3 if smoke else None)
    if smoke:
        specs = [lb(50, .05, 1.), lb(5, .1, .5), rd(1., 1.), rd(.5, .5), rd(.5, 1., 'match_luma')]
        precompute_separations(self57, specs)
        precompute_rdnet(self57, [1.0, 0.5])
        seg = Segmenter(self57)
        validate(self57, seg)
        evaluate(self57, seg, specs, 'smoke')
        seg.release()
        return
    s1 = stage1(settings)
    precompute_separations(self57, [*s1, *OFFICIAL.values()])
    precompute_rdnet(self57, settings['rdnet_scales_precomputed'])
    seg = Segmenter(self57)
    validate(self57, seg)
    evaluate(self57, seg, s1, 'stage1')
    s2 = stage2(self57, settings)
    log(f'stage2: {len(s2)} settings: ' + ', '.join(setting_id(s) for s in s2))
    precompute_separations(self57, s2)
    evaluate(self57, seg, s2, 'stage2')
    seg.release(); del seg
    write_report(self57)
    # ACDC night/val106 confirmation of the selected settings
    acdc = Dataset('acdc_val106')
    picks = [{'method': 'original'}, *OFFICIAL.values(), best_of(self57, 'li_brown'), best_of(self57, 'rdnet')]
    loco_any = read_json(PUBLIC / 'summary.json')['leave_one_clip_out']
    for family in ('li_brown', 'rdnet'):
        for sid in set(loco_any[family]['choices'].values()):
            if sid != 'original':
                picks.append(completed(self57)[sid])
    unique = {}
    for p in picks:
        unique.setdefault(setting_id(p), p)
    picks = list(unique.values())
    log('acdc picks: ' + ', '.join(unique))
    precompute_separations(acdc, picks)
    precompute_rdnet(acdc, sorted({p['scale'] for p in picks if p['method'] == 'rdnet'}))
    seg = Segmenter(acdc)
    validate(acdc, seg)
    evaluate(acdc, seg, picks, 'acdc')
    seg.release()
    write_report(self57, acdc)
    log('ALL DONE')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'all')
