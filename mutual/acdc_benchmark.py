"""Fixed ACDC night/train pilot: five preprocessing branches and frozen SAM 3.

Raw predictions are resumable and local. Dataset scores pool confusion counts;
per-image means are diagnostics, never substitutes for the pooled result.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import gc
import hashlib
import json
import random
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gary.reflection.li_brown import blend, separate
from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import Sam3Segmenter, postprocess_chunks, validate_config
from sam3_baseline.results import COLORS, save_predictions
from yun_tong.exposure.classical import enhance_with_diagnostics

BRANCHES = ('original', 'a_global', 'b_local', 'lb_half', 'lb_full')
TITLES = {'original': 'Original', 'a_global': 'Exposure A: global',
          'b_local': 'Exposure B: local', 'lb_half': 'Li-Brown: strength 0.5',
          'lb_full': 'Li-Brown: strength 1.0'}
NAMES = {1: 'car', 2: 'building', 3: 'traffic light', 4: 'sign'}
TRAIN_IDS = {1: 13, 2: 2, 3: 6, 4: 7}
SELECTION = 'mutual/configs/acdc_train20_selection.json'
PUBLIC = 'mutual/results/acdc_train20'
IMPLEMENTATIONS = ('mutual/acdc_benchmark.py', 'yun_tong/exposure/classical.py',
                   'gary/reflection/li_brown.py', 'sam3_baseline/model.py',
                   'sam3_baseline/results.py', 'sam3_baseline/common.py')


def select_train_rows(rows, seed=253, per_sequence=4):
    """One seeded draw per temporal quartile of each training sequence."""
    groups = defaultdict(list)
    for row in rows:
        if row['split'] == 'train':
            groups[row['sequence']].append(row)
    rng, selected = random.Random(seed), []
    for sequence, items in sorted(groups.items()):
        items = sorted(items, key=lambda r: r['id'])
        if len(items) < per_sequence:
            raise ValueError(f'Too few training images in {sequence}')
        for indexes in np.array_split(np.arange(len(items)), per_sequence):
            selected.append(dict(items[rng.choice(indexes.tolist())]))
    return selected


def freeze_selection(root):
    root = Path(root)
    source = root / 'data/external/acdc/night_trainval_manifest.json'
    manifest = read_json(source)
    if manifest['status'] != 'ready':
        raise ValueError('ACDC image/GT pairs are not ready')
    selected = select_train_rows(manifest['images'])
    if len(selected) != 20 or len({r['sequence'] for r in selected}) != 5:
        raise ValueError('This pilot requires 20 train frames from five sequences')
    frames = []
    for row in selected:
        frame = {k: row[k] for k in ('id', 'split', 'sequence', 'width', 'height')}
        for key in ('rgb', 'labelTrainIds'):
            relative = 'data/external/acdc/' + row[key]
            if '/night/train/' not in relative:
                raise ValueError('Non-training source in pilot')
            frame[key] = relative
            frame[key + '_sha256'] = sha256(root / relative)
        frames.append(frame)
    selection = {'schema_version': 1, 'dataset': 'ACDC', 'condition': 'night',
        'split': 'train', 'seed': 253, 'count': 20,
        'sampling': 'Five sequences, four frames per sequence; one seeded uniform draw in each temporal quartile of the filename-sorted training frames. No image content, GT, or prediction is used for selection.',
        'sampling_scope': 'Sequence-balanced exploratory subset; not a random image-weighted estimate of all 400 training images.',
        'source_manifest_sha256': sha256(source), 'frames': frames}
    target = root / SELECTION
    if target.exists():
        if read_json(target) != selection:
            raise ValueError('Frozen selection differs; use a new experiment version')
    else:
        write_json(target, selection)
    return selection


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_sources(root, record):
    for name, digest in record['protected_sha256'].items():
        if sha256(Path(root) / name) != digest:
            raise ValueError(f'Source or experiment setting changed: {name}')


def verify_outputs(run, record):
    seen = set()
    for row in record['images']:
        if sha256(Path(run) / row['file']) != row['sha256']:
            raise ValueError(f'Prepared input changed: {row["file"]}')
    inputs = {(r['frame'], r['branch']): r for r in record['images']}
    for pair in record['pairs']:
        key = (pair['frame'], pair['branch'], pair['category_id'])
        if key in seen or pair['category_id'] not in NAMES:
            raise ValueError('Duplicate or invalid prediction key')
        seen.add(key)
        if pair['input_sha256'] != inputs[key[:2]]['sha256']:
            raise ValueError('Prediction/input provenance mismatch')
        if sha256(Path(run) / pair['mask_file']) != pair['mask_sha256']:
            raise ValueError(f'Prediction changed: {pair["mask_file"]}')


def prepare_run(root, force_new=False):
    root = Path(root)
    selection = freeze_selection(root)
    config = read_json(root / 'configs/baseline.json')
    validate_config(config)
    exposure = read_json(root / 'yun_tong/configs/classical_pilot.json')
    reflection = read_json(root / 'gary/configs/li_brown_pilot.json')
    source_paths = [SELECTION, 'configs/baseline.json', 'yun_tong/configs/classical_pilot.json',
                    'gary/configs/li_brown_pilot.json', *IMPLEMENTATIONS]
    source_paths += [f[k] for f in selection['frames'] for k in ('rgb', 'labelTrainIds')]
    protected = {p: sha256(root / p) for p in source_paths}
    current_environment = environment()
    signature = _fingerprint({'protected': protected, 'packages': current_environment['packages'],
                              'python': current_environment['python'], 'branches': BRANCHES})
    public = root / PUBLIC
    public.mkdir(parents=True, exist_ok=True)
    pointer = public / 'latest_run.json'
    if pointer.exists() and not force_new:
        run = root / read_json(pointer)['run_directory']
        record = read_json(run / 'summary.json')
        if record['signature'] != signature:
            raise ValueError('Settings/code/environment changed; set FORCE_NEW_RUN=True')
        if record['status'] == 'preparing':
            raise ValueError('Preparation was interrupted; set FORCE_NEW_RUN=True')
        verify_sources(root, record)
        verify_outputs(run, record)
        print(f'Reusing verified run: {run.relative_to(root)} ({len(record["pairs"])}/400 pairs)', flush=True)
        return run
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = root / 'outputs/mutual/acdc_train20' / stamp
    for name in ('inputs', 'masks', 'semantic', 'figures'):
        (run / name).mkdir(parents=True)
    record = {'status': 'preparing', 'signature': signature, 'selection': selection,
        'config': config, 'exposure_settings': exposure, 'reflection_settings': reflection,
        'environment': current_environment, 'protected_sha256': protected,
        'branches': list(BRANCHES), 'images': [], 'pairs': [], 'separation': [],
        'sam_warmup_prompts': 0, 'model': None,
        'timing_policy': 'One measured preprocessing pass per branch. Li-Brown decomposition is shared by its two strengths and reported separately. SAM prompt timing includes processor, model, postprocessing and device transfers; excludes PNG/NPZ writing and cleanup. No warmup; timings are exploratory.',
        'input_policy': 'Native 1920x1080 RGB grid; no additional color-profile conversion or geometric changes. Enhancement outputs are rounded to uint8 PNG. SAM internal resize is identical across branches.',
        'ground_truth_modified': False, 'validation_or_test_images_used': False}
    write_json(run / 'summary.json', record)
    write_json(pointer, {'run_directory': str(run.relative_to(root)), 'signature': signature})
    for index, frame in enumerate(selection['frames'], 1):
        with Image.open(root / frame['rgb']) as image:
            if image.mode != 'RGB' or image.size != (frame['width'], frame['height']):
                raise ValueError('Unexpected ACDC image format or grid')
            rgb = np.asarray(image, dtype=np.float32) / np.float32(255)
        immutable = rgb.copy()
        tick = time.perf_counter()
        background, _, info = separate(rgb, reflection['li_brown'])
        separation_seconds = time.perf_counter() - tick
        record['separation'].append({'frame': frame['id'], 'seconds': separation_seconds,
                                      'iteration_trace': info['iteration_trace']})
        for branch in BRANCHES:
            target = run / 'inputs' / f'{frame["id"]}__{branch}.png'
            tick, diagnostics = time.perf_counter(), {}
            if branch == 'original':
                result = rgb
            elif branch in ('a_global', 'b_local'):
                settings = next(b['config'] for b in exposure['branches'] if b['id'] == branch)
                result, diagnostics = enhance_with_diagnostics(rgb, settings)
            else:
                result = blend(rgb, background, .5 if branch == 'lb_half' else 1.)
            seconds = time.perf_counter() - tick if branch != 'original' else 0.
            if (result.shape != rgb.shape or result.dtype != np.float32 or
                    not np.isfinite(result).all() or result.min() < 0 or result.max() > 1):
                raise ValueError('Invalid preprocessing output')
            if not np.array_equal(rgb, immutable):
                raise ValueError('Preprocessing modified its original input')
            if branch == 'original':
                shutil.copyfile(root / frame['rgb'], target)
            else:
                Image.fromarray(np.rint(result * 255).clip(0, 255).astype(np.uint8)).save(target)
            record['images'].append({'frame': frame['id'], 'branch': branch,
                'file': str(target.relative_to(run)), 'sha256': sha256(target),
                'preprocessing_seconds': seconds, 'diagnostics': diagnostics})
        write_json(run / 'summary.json', record)
        print(f'Prepared {index}/20: {frame["id"]}', flush=True)
    verify_sources(root, record)
    record['status'] = 'images_ready'
    write_json(run / 'summary.json', record)
    return run


def run_inference(root, run, model_dir, device='mps'):
    import torch
    from transformers.utils import logging as hf_logging
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record)
    verify_outputs(run, record)
    if len(record['pairs']) == 400:
        print('All 400 verified prompt predictions already exist; no new model calls.', flush=True)
        return record
    if len(record['images']) != 100:
        raise ValueError('Finish preparation before inference')
    if record.get('device', device) != device:
        raise ValueError('Resume requires the original device backend')
    torch.set_num_threads(4)
    hf_logging.set_verbosity_error()
    segmenter = None
    try:
        record.update(status='loading_model', device=device)
        write_json(run / 'summary.json', record)
        segmenter = Sam3Segmenter(Path(model_dir), record['config'], device)
        if record['model'] is not None and record['model'] != segmenter.details:
            raise ValueError('Model/processor changed since the earlier predictions')
        record.update(status='running', model=segmenter.details)
        existing = {(p['frame'], p['branch'], p['category_id']) for p in record['pairs']}
        frames = {f['id']: f for f in record['selection']['frames']}
        for row in record['images']:
            frame = frames[row['frame']]
            with Image.open(run / row['file']) as source:
                image = source.convert('RGB')
            for category, prompt in enumerate(record['config']['prompts'], 1):
                if (row['frame'], row['branch'], category) in existing:
                    continue
                segmenter.synchronize()
                tick = time.perf_counter()
                inputs = segmenter.processor(images=image, text=prompt, return_tensors='pt').to(device)
                with torch.inference_mode():
                    outputs = segmenter.model(**inputs)
                    chunks = list(postprocess_chunks(segmenter.processor, outputs, image.height, image.width, record['config']))
                masks = np.concatenate([c[0] for c in chunks])
                boxes = np.concatenate([c[1] for c in chunks])
                scores = np.concatenate([c[2] for c in chunks])
                segmenter.synchronize()
                seconds = time.perf_counter() - tick
                predictions = [{'mask': m, 'box_xyxy': b.tolist(), 'score': float(s),
                    'category_id': category, 'prompt': prompt} for m, b, s in zip(masks, boxes, scores)]
                target = run / 'masks' / f'{row["frame"]}__{row["branch"]}__{category}.npz'
                save_predictions(target, predictions, image.height, image.width)
                record['pairs'].append({'frame': row['frame'], 'branch': row['branch'],
                    'category_id': category, 'prompt': prompt, 'input_sha256': row['sha256'],
                    'mask_file': str(target.relative_to(run)), 'mask_sha256': sha256(target),
                    'candidate_count': len(scores), 'accepted_count': int((scores >= record['config']['display_threshold']).sum()),
                    'seconds': seconds})
                write_json(run / 'summary.json', record)
                message = f'{len(record["pairs"]):03d}/400 {frame["id"]} {row["branch"]} {prompt}: {seconds:.2f}s'
                with (run / 'progress.log').open('a') as log:
                    log.write(message + '\n')
                if category == 4 or len(record['pairs']) == 1:
                    print(message, flush=True)
                del inputs, outputs, chunks, masks, boxes, scores, predictions
                gc.collect()
                if device == 'mps':
                    torch.mps.empty_cache()
                elif device == 'cuda':
                    torch.cuda.empty_cache()
        if len(record['pairs']) != 400:
            raise ValueError('Incomplete inference coverage')
        record['status'] = 'inference_complete'
        write_json(run / 'summary.json', record)
        return record
    except BaseException as exc:
        record.update(status='interrupted_or_failed', error_type=type(exc).__name__)
        write_json(run / 'summary.json', record)
        raise
    finally:
        del segmenter
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
        elif device == 'cuda':
            torch.cuda.empty_cache()


def project_target(labels):
    if labels.ndim != 2 or not np.isin(labels, list(range(19)) + [255]).all():
        raise ValueError('Expected Cityscapes train IDs 0..18 or ignore 255')
    target = np.zeros(labels.shape, np.uint8)
    for category, train_id in TRAIN_IDS.items():
        target[labels == train_id] = category
    return target, labels != 255


def merge_instances(prediction, best_score, masks, scores, category, threshold=.5):
    if masks.dtype != bool or masks.shape != (len(scores), *prediction.shape):
        raise ValueError('Invalid instance mask shape/dtype')
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid prediction scores')
    for mask, score in zip(masks, scores):
        if score >= threshold:
            chosen = mask & (score >= best_score)
            prediction[chosen] = category
            best_score[chosen] = score


def confusion_counts(prediction, target, valid):
    if prediction.shape != target.shape or valid.shape != target.shape or valid.dtype != bool:
        raise ValueError('Semantic map/valid-mask dimensions disagree')
    if not np.isin(prediction, range(5)).all() or not np.isin(target, range(5)).all():
        raise ValueError('Unexpected project class ID')
    return np.bincount((target[valid].astype(np.int64) * 5 + prediction[valid]).ravel(),
                       minlength=25).reshape(5, 5)


def scores_from_confusion(confusion):
    confusion = np.asarray(confusion)
    if confusion.shape != (5, 5) or np.any(confusion < 0):
        raise ValueError('Expected nonnegative 5x5 confusion counts')
    classes = {}
    for category, name in NAMES.items():
        tp = int(confusion[category, category])
        fp = int(confusion[:, category].sum()) - tp
        fn = int(confusion[category, :].sum()) - tp
        union = tp + fp + fn
        classes[name] = {'IoU': tp / union if union else None, 'TP': tp, 'FP': fp,
                         'FN': fn, 'union': union, 'GT_pixels': tp + fn}
    included = [c['IoU'] for c in classes.values() if c['IoU'] is not None]
    return {'per_class': classes, 'mIoU': float(np.mean(included)) if included else None,
            'classes_with_union': len(included), 'confusion_matrix': confusion.tolist()}


def _write_csv(path, rows):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def evaluate_run(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record)
    verify_outputs(run, record)
    frames = record['selection']['frames']
    expected = {(f['id'], b, c) for f in frames for b in BRANCHES for c in NAMES}
    pairs = {(p['frame'], p['branch'], p['category_id']): p for p in record['pairs']}
    if set(pairs) != expected or len(record['pairs']) != 400:
        raise ValueError('All 400 frame/branch/prompt predictions are required')
    totals = {b: np.zeros((5, 5), np.int64) for b in BRANCHES}
    sequence_totals = defaultdict(lambda: np.zeros((5, 5), np.int64))
    supports, per_image, semantic_files = [], [], []
    for frame in frames:
        labels = np.asarray(Image.open(root / frame['labelTrainIds']))
        if labels.shape != (frame['height'], frame['width']):
            raise ValueError('GT grid differs from the original image')
        target, valid = project_target(labels)
        supports.append({'frame': frame['id'], 'sequence': frame['sequence'],
            'valid_pixels': int(valid.sum()), 'ignored_pixels': int((~valid).sum()),
            **{name: int(np.count_nonzero(target == c)) for c, name in NAMES.items()}})
        for branch in BRANCHES:
            prediction = np.zeros(labels.shape, np.uint8)
            best_score = np.full(labels.shape, -np.inf, np.float32)
            for category in NAMES:
                pair = pairs[(frame['id'], branch, category)]
                with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                    if not np.all(data['category_ids'] == category):
                        raise ValueError('Prediction class metadata mismatch')
                    merge_instances(prediction, best_score, data['masks'], data['scores'],
                                    category, record['config']['display_threshold'])
            counts = confusion_counts(prediction, target, valid)
            # Independent boolean counts catch target mapping and indexing errors.
            for category in NAMES:
                assert counts[category, category] == np.count_nonzero(valid & (target == category) & (prediction == category))
                assert counts[:, category].sum() == np.count_nonzero(valid & (prediction == category))
                assert counts[category, :].sum() == np.count_nonzero(valid & (target == category))
            totals[branch] += counts
            sequence_totals[(frame['sequence'], branch)] += counts
            scores = scores_from_confusion(counts)
            per_image.append({'frame': frame['id'], 'sequence': frame['sequence'], 'branch': branch,
                'mIoU': scores['mIoU'], 'classes_with_union': scores['classes_with_union'],
                **{name + '_IoU': r['IoU'] for name, r in scores['per_class'].items()}})
            output = run / 'semantic' / f'{frame["id"]}__{branch}.png'
            Image.fromarray(prediction).save(output)
            semantic_files.append({'frame': frame['id'], 'branch': branch,
                                   'file': str(output.relative_to(run)), 'sha256': sha256(output)})
    results = {b: scores_from_confusion(totals[b]) for b in BRANCHES}
    baseline = results['original']['mIoU']
    summary_rows = []
    for branch in BRANCHES:
        result = results[branch]
        times = [p['seconds'] for p in record['pairs'] if p['branch'] == branch]
        prep = [r['preprocessing_seconds'] for r in record['images'] if r['branch'] == branch]
        sep = [r['seconds'] for r in record['separation']]
        summary_rows.append({'branch': branch, 'images': len(frames), 'mIoU_percent': result['mIoU'] * 100,
            'delta_vs_original_pp': (result['mIoU'] - baseline) * 100,
            **{name + '_IoU_percent': r['IoU'] * 100 if r['IoU'] is not None else None for name, r in result['per_class'].items()},
            'mean_SAM_seconds_per_image': sum(times) / len(frames),
            'mean_preprocessing_seconds_per_image': float(np.mean(prep)) + (float(np.mean(sep)) if branch.startswith('lb_') else 0.)})
    metrics = {'status': 'complete', 'dataset': 'ACDC night/train', 'images': 20,
        'run_directory': str(run.relative_to(root)), 'selection_sha256': sha256(root / SELECTION),
        'metric': 'Pooled project-class semantic mIoU; not instance AP or official ACDC 19-class mIoU',
        'aggregation': 'Sum the 5x5 confusion matrices across all 20 images, then compute each target class IoU and their mean. Do not average per-image mIoU.',
        'class_mapping': TRAIN_IDS, 'score_threshold': record['config']['display_threshold'],
        'mask_threshold': record['config']['mask_threshold'],
        'candidate_threshold': record['config']['candidate_threshold'],
        'overlap_policy': 'Highest instance score wins per pixel. At ties, later instances win; fixed class order car/building/traffic light/sign.',
        'ignore_policy': 'Ignore only labelTrainIds 255. Other labeled classes remain in the evaluation domain and can contribute false positives. Do not exclude invIds automatically.',
        'absent_class_policy': 'A class with zero pooled union is N/A; predicted pixels without GT contribute false positives and IoU=0.',
        'sign_scope': 'ACDC GT covers traffic signs; the fixed SAM prompt sign is broader. This mismatch is retained and disclosed.',
        'limitations': ['Sequence-balanced 20-image training subset; exploratory, not validation/test performance.',
            'Fixed pilot parameters, no accuracy-based tuning in this run.',
            'Nighttime ACDC capture is in front of the windshield. Reflection branches test transfer, not verified windshield-reflection removal.',
            'ACDC semantic labels are not corrected RGB reference images; no PSNR/SSIM is computed.',
            'One measured inference pass with no warmup; runtime is a diagnostic.'],
        'results': results, 'summary': summary_rows, 'per_image': per_image,
        'per_sequence': {s: {b: scores_from_confusion(sequence_totals[(s, b)]) for b in BRANCHES}
                         for s in sorted({f['sequence'] for f in frames})},
        'ground_truth_support': supports, 'semantic_files': semantic_files,
        'verification': {'all_400_prediction_hashes_checked': True, 'all_100_input_hashes_checked': True,
                         'sources_and_settings_unchanged': True, 'independent_boolean_count_checks': True},
        'model': record['model'], 'environment': record['environment'],
        'actual_prompt_predictions': len(record['pairs']),
        'sources': ['https://acdc.vision.ee.ethz.ch/overview',
                    'https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py']}
    write_json(run / 'metrics.json', metrics)
    public = root / PUBLIC
    write_json(public / 'metrics.json', metrics)
    _write_csv(public / 'summary.csv', summary_rows)
    _write_csv(public / 'per_image.csv', per_image)
    _write_csv(public / 'ground_truth_support.csv', supports)
    shutil.copyfile(root / SELECTION, public / 'selection.json')
    record.update(status='complete', metrics_sha256=sha256(run / 'metrics.json'))
    write_json(run / 'summary.json', record)
    return metrics


def _font(size):
    for path in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _overlay(image, labels):
    pixels = np.array(image.convert('RGB'), dtype=np.float32)
    for category, color in COLORS.items():
        mask = labels == category
        pixels[mask] = .55 * pixels[mask] + .45 * np.array(color)
    return Image.fromarray(np.rint(pixels).astype(np.uint8))


def render_figures(root, run, metrics):
    """Choose first sampled frame per sequence, without ranking by results."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    frames = record['selection']['frames']
    public = root / PUBLIC / 'figures'
    public.mkdir(parents=True, exist_ok=True)
    contact = Image.new('RGB', (1280, 1040), '#f7f9fc')
    draw = ImageDraw.Draw(contact)
    for i, frame in enumerate(frames):
        x, y = (i % 4) * 320, (i // 4) * 208
        with Image.open(root / frame['rgb']) as im:
            contact.paste(im.resize((320, 180), Image.Resampling.LANCZOS), (x, y + 28))
        draw.text((x + 5, y + 6), frame['id'], font=_font(13), fill='#172b3a')
    contact.save(public / 'selection_contact_sheet.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    labels = ['Original', 'Exposure A', 'Exposure B', 'Li-Brown 0.5', 'Li-Brown 1.0']
    values = [r['mIoU_percent'] for r in metrics['summary']]
    bars = axes[0].bar(labels, values, color=['#637383', '#007f83', '#10a5a8', '#b67531', '#d09a58'])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set(ylabel='Pooled four-class mIoU (%)', ylim=(0, min(100, max(values) + 10)), title='ACDC night/train: fixed 20-image pilot')
    axes[0].tick_params(axis='x', rotation=20)
    matrix = np.array([[metrics['results'][b]['per_class'][n]['IoU'] for n in NAMES.values()] for b in BRANCHES], dtype=float) * 100
    heat = axes[1].imshow(matrix, vmin=0, vmax=100, cmap='YlGnBu', aspect='auto')
    axes[1].set_xticks(range(4), ['Car', 'Building', 'Traffic light', 'Traffic sign*'])
    axes[1].set_yticks(range(5), labels)
    axes[1].tick_params(axis='x', rotation=20)
    axes[1].set_title('Pooled per-class IoU (%)')
    for i in range(5):
        for j in range(4):
            axes[1].text(j, i, f'{matrix[i,j]:.1f}' if np.isfinite(matrix[i,j]) else 'N/A', ha='center', va='center', color='white' if matrix[i,j] > 60 else '#172b3a')
    fig.colorbar(heat, ax=axes[1], fraction=.035)
    fig.savefig(public / 'aggregate_metrics.png', dpi=150)
    plt.close(fig)
    chosen = {}
    for frame in frames:
        chosen.setdefault(frame['sequence'], frame)
    examples = []
    for sequence, frame in chosen.items():
        canvas = Image.new('RGB', (1440, 720), '#f7f9fc')
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 12), f'{frame["id"]} | train pilot | native-grid masks, thumbnails for display', font=_font(22), fill='#172b3a')
        with Image.open(root / frame['rgb']) as source:
            target, _ = project_target(np.asarray(Image.open(root / frame['labelTrainIds'])))
            panels = [_overlay(source, target)]
        titles = ['Ground truth: four target classes']
        for branch in BRANCHES:
            with Image.open(run / 'inputs' / f'{frame["id"]}__{branch}.png') as im:
                pred = np.asarray(Image.open(run / 'semantic' / f'{frame["id"]}__{branch}.png'))
                panels.append(_overlay(im, pred))
            row = next(r for r in metrics['per_image'] if r['frame'] == frame['id'] and r['branch'] == branch)
            value = row['mIoU']
            titles.append(f'{TITLES[branch]} | image mIoU {value*100:.1f}%' if value is not None else TITLES[branch] + ' | N/A')
        for i, (panel, title) in enumerate(zip(panels, titles)):
            x, y = (i % 3) * 480, 54 + (i // 3) * 312
            draw.text((x + 8, y), title, font=_font(17), fill='#172b3a')
            canvas.paste(panel.resize((464, 261), Image.Resampling.LANCZOS), (x + 8, y + 29))
        legend = 'Car: cyan  |  Building: gold  |  Traffic light: pink  |  Sign: green  |  GT traffic sign vs. broader SAM sign prompt'
        draw.text((16, 688), legend, font=_font(16), fill='#172b3a')
        path = public / f'{sequence}_comparison.png'
        canvas.save(path)
        examples.append(str(path.relative_to(root)))
    output = {'selection': str((public / 'selection_contact_sheet.png').relative_to(root)),
              'aggregate': str((public / 'aggregate_metrics.png').relative_to(root)),
              'examples': examples}
    write_json(root / PUBLIC / 'figures.json', output)
    return output
