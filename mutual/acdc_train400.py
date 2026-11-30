"""Resumable seven-branch ACDC night/train benchmark; train20 remains unchanged."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gc
import importlib.metadata
import shutil
import time
import warnings

import numpy as np
from PIL import Image

from mutual.acdc_benchmark import (
    NAMES, TRAIN_IDS, TITLES as PILOT_TITLES, _fingerprint, _write_csv,
    project_target, merge_instances, confusion_counts, scores_from_confusion,
    verify_sources, verify_outputs, _overlay,
)
from gary.reflection.ai import ReflectionAI, check_assets as check_ai_assets, backend_check as ai_backend_check
from gary.reflection.li_brown import blend, separate
from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import Sam3Segmenter, check_model_files, postprocess_chunks, validate_config
from yun_tong.exposure.classical import enhance_with_diagnostics, LUMA
from yun_tong.exposure.slot import ExposureSlot, check_assets, select_device, backend_check

CONFIG = 'mutual/configs/acdc_train400.json'
PUBLIC = 'mutual/results/acdc_train400'
BRANCHES = ('original', 'a_global', 'b_local', 'lb_half', 'lb_full', 'exposure_slot', 'reflection_ai')
TITLES = {**PILOT_TITLES, 'exposure_slot': 'Exposure-slot', 'reflection_ai': 'AI reflection: RDNet'}
LABELS = {'original': 'Original', 'a_global': 'Exposure A', 'b_local': 'Exposure B', 'lb_half': 'Li–Brown 0.5',
          'lb_full': 'Li–Brown 1.0', 'exposure_slot': 'Exposure-slot', 'reflection_ai': 'RDNet (AI)'}
COLORS = {'original': '#627788', 'a_global': '#007f83', 'b_local': '#10a5a8', 'lb_half': '#b67531',
          'lb_full': '#d09a58', 'exposure_slot': '#7853b8', 'reflection_ai': '#c0396b'}
IMPLEMENTATIONS = ('mutual/acdc_train400.py', 'mutual/acdc_benchmark.py',
    'yun_tong/exposure/classical.py', 'yun_tong/exposure/slot.py', 'gary/reflection/li_brown.py',
    'gary/reflection/ai.py',
    'sam3_baseline/model.py', 'sam3_baseline/common.py', 'sam3_baseline/results.py')


def train_rows(manifest):
    """Select every train frame; fail on duplicates, split/path leaks or count drift."""
    if manifest['status'] != 'ready' or manifest['condition'] != 'night':
        raise ValueError('Require a ready ACDC night manifest')
    rows = sorted((r for r in manifest['images'] if r['split'] == 'train'), key=lambda r: (r['sequence'], r['id']))
    if len(rows) != 400 or len({r['id'] for r in rows}) != 400 or len({r['sequence'] for r in rows}) != 5:
        raise ValueError('Require exactly 400 unique training frames from five sequences')
    for row in rows:
        if (row['width'], row['height']) != (1920, 1080):
            raise ValueError('Unexpected native ACDC image size')
        for key, prefix in [('rgb', 'rgb_anon'), ('labelTrainIds', 'gt')]:
            path = Path(row[key])
            if path.is_absolute() or '..' in path.parts or path.parts[:3] != (prefix, 'night', 'train'):
                raise ValueError('Non-training or unsafe source path')
    return rows


def freeze_selection(root):
    root = Path(root)
    settings = read_json(root / CONFIG)
    source = root / settings['source_manifest']
    destination = root / settings['selection']
    frozen = read_json(destination) if destination.exists() else None
    if frozen is not None:
        if (frozen.get('count') != 400 or len(frozen['frames']) != 400 or
                frozen.get('dataset') != 'ACDC' or frozen.get('condition') != 'night' or
                frozen.get('split') != 'train'):
            raise ValueError('Invalid frozen train400 manifest')
        # A teammate needs the pinned bytes, not a timestamped downloader receipt.
        rows = []
        for frame in frozen['frames']:
            row = {k: frame[k] for k in ('id', 'split', 'sequence', 'width', 'height')}
            for key in ('rgb', 'labelTrainIds'):
                if not frame[key].startswith('data/external/acdc/'):
                    raise ValueError('Unexpected frozen ACDC path')
                row[key] = frame[key].removeprefix('data/external/acdc/')
            rows.append(row)
        manifest = {'status': 'ready', 'condition': 'night', 'images': rows}
        expected = {f['id']: f for f in frozen['frames']}
    else:
        manifest = read_json(source)
        expected = {}
    frames = []
    for row in train_rows(manifest):
        frame = {k: row[k] for k in ('id', 'split', 'sequence', 'width', 'height')}
        for key in ('rgb', 'labelTrainIds'):
            frame[key] = 'data/external/acdc/' + row[key]
            path = root / frame[key]
            frame[key + '_sha256'] = sha256(path)
            if expected and frame[key + '_sha256'] != expected[frame['id']][key + '_sha256']:
                raise ValueError(f'Image/GT differs from frozen selection: {path.name}')
            with Image.open(path) as im:
                if im.size != (1920, 1080) or (key == 'rgb' and im.mode != 'RGB'):
                    raise ValueError(f'Unexpected image/GT format: {path.name}')
        frames.append(frame)
    if frozen is not None:
        if frames != frozen['frames']:
            raise ValueError('Frozen train400 membership/order changed')
        return frozen
    selection = {'schema_version': 1, 'dataset': 'ACDC', 'condition': 'night', 'split': 'train',
        'count': 400, 'sampling': 'All 400 night/train frames; no subsampling or result-based selection.',
        'source_manifest_sha256': sha256(source), 'frames': frames}
    write_json(destination, selection)
    return selection


def _environment():
    info = environment()
    for name in ('scipy', 'einops', 'timm'):
        info['packages'][name] = importlib.metadata.version(name)
    return info


def _runtime_key(info):
    return {k: info[k] for k in ('python', 'platform', 'packages')}


def model_matches(live, saved):
    """Compare model metadata after JSON normalization (processor tuples -> lists)."""
    return _fingerprint(live) == _fingerprint(saved)


def local_run_from_pointer(root, pointer):
    """An absent teammate's cache is optional; a damaged local run is an error."""
    root, pointer = Path(root).resolve(), Path(pointer)
    if not pointer.exists():
        return None
    relative = Path(read_json(pointer)['run_directory'])
    run = (root / relative).resolve()
    if relative.is_absolute() or not run.is_relative_to(root / 'outputs'):
        raise ValueError('Run pointer must refer to a local outputs/ directory')
    if not run.exists():
        print(f'Optional local run is absent: {relative}; its cache will not be reused.', flush=True)
        return None
    if not (run / 'summary.json').is_file():
        raise ValueError('Local run exists but its summary is missing')
    return run


def _copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.tmp')
    shutil.copyfile(source, tmp)
    tmp.replace(target)


def _png(target, pixels):
    tmp = target.with_name(target.name + '.tmp')
    Image.fromarray(pixels).save(tmp, format='PNG')
    tmp.replace(target)


def _save(run, record):
    write_json(Path(run) / 'summary.json', record)


def _cleanup(device):
    import torch
    gc.collect()
    if device == 'mps':
        torch.mps.empty_cache()
    elif device == 'cuda':
        torch.cuda.empty_cache()


def preflight(root, model_dir, device='auto'):
    root = Path(root)
    settings = read_json(root / CONFIG)
    selection = freeze_selection(root)
    if settings['branches'] != list(BRANCHES):
        raise ValueError(f'This experiment fixes {len(BRANCHES)} branches: {list(BRANCHES)}')
    baseline = read_json(root / settings['baseline_config']); validate_config(baseline)
    check_assets(root, read_json(root / settings['slot_config']))
    check_ai_assets(root, read_json(root / settings['ai_config']))
    model = check_model_files(Path(model_dir))
    resolved = select_device(device)
    result = {'images': 400, 'sequences': dict(Counter(f['sequence'] for f in selection['frames'])),
        'branches': list(BRANCHES), 'prompts': baseline['prompts'],
        'expected_predictions': 400 * len(BRANCHES) * len(NAMES),
        'device': resolved, 'free_disk_GB': shutil.disk_usage(root).free / 1e9,
        'model_provenance': model, 'environment': _environment(),
        'scope': 'Training split only. No validation or test image/GT opened.'}
    print(f"Verified 400 RGB/GT pairs; {len(BRANCHES)} branches × {len(NAMES)} prompts = "
          f"{result['expected_predictions']:,} predictions. Device: {resolved}")
    print('Sequences:', result['sequences'])
    print(f"Available disk: {result['free_disk_GB']:.1f} GB. Raw PNG/NPZ files stay in ignored outputs/.")
    return result


def prepare_run(root, model_dir, device='auto', force_new=False, smoke=False, reuse_pilot=True):
    """Initialize/resume metadata only; image preparation is a separate stage."""
    root = Path(root)
    pre = preflight(root, model_dir, device)
    settings = read_json(root / CONFIG)
    selection = read_json(root / settings['selection'])
    if smoke:
        # One fresh frame and one frame from the existing pilot exercise both paths.
        by_id = {f['id']: f for f in selection['frames']}
        selection = {**selection, 'count': 2, 'frames': [by_id[x] for x in
            ('GOPR0351_frame_000159', 'GOPR0351_frame_000204')],
            'sampling': 'Two fixed train-only implementation checks; not train400 scores.'}
    paths = [CONFIG, settings['selection'], *IMPLEMENTATIONS,
             *(settings[k] for k in ('baseline_config', 'exposure_config', 'reflection_config', 'slot_config', 'ai_config'))]
    slot = read_json(root / settings['slot_config'])
    paths += [slot['checkpoint']['relative_path']]
    paths += [slot['source']['directory'] + '/' + name for name in slot['source']['files']]
    ai = read_json(root / settings['ai_config'])
    paths += [ai['checkpoints']['directory'] + '/' + name for name in ai['checkpoints']['files']]
    paths += [ai['source']['directory'] + '/' + name for name in ai['source']['files']]
    paths += [f[k] for f in selection['frames'] for k in ('rgb', 'labelTrainIds')]
    protected = {p: sha256(root / p) for p in paths}
    signature = _fingerprint({'protected': protected, 'runtime': _runtime_key(pre['environment']),
        'model': pre['model_provenance'], 'device': pre['device'], 'smoke': smoke, 'reuse_pilot': reuse_pilot})
    area = 'acdc_train400_smoke' if smoke else 'acdc_train400'
    public = root / ('outputs/mutual/acdc_train400_smoke' if smoke else PUBLIC)
    public.mkdir(parents=True, exist_ok=True)
    pointer = public / 'latest_run.json'
    previous = local_run_from_pointer(root, pointer) if not force_new else None
    if previous is not None:
        run = previous
        record = read_json(run / 'summary.json')
        if record['signature'] != signature:
            raise ValueError('Code/settings/environment/backend changed; set FORCE_NEW_RUN=True')
        verify_sources(root, record); verify_outputs(run, record)
        validate_coverage(record, require_complete=False)
        print(f"Resuming {len(record['images'])}/{record['expected_images']} inputs; "
              f"{len(record['pairs'])}/{record['expected_predictions']} predictions", flush=True)
        return run
    run = root / 'outputs/mutual' / area / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    for folder in ('inputs', 'masks', 'semantic', 'figures'):
        (run / folder).mkdir(parents=True)
    record = {'status': 'initialized', 'signature': signature, 'smoke': smoke,
        'public_directory': public.relative_to(root).as_posix(), 'selection': selection,
        'settings': settings, 'config': read_json(root / settings['baseline_config']),
        'exposure_settings': read_json(root / settings['exposure_config']),
        'reflection_settings': read_json(root / settings['reflection_config']), 'slot_settings': slot,
        'ai_settings': ai, 'ai_model': None,
        'environment': pre['environment'], 'device': pre['device'], 'sam_provenance': pre['model_provenance'],
        'protected_sha256': protected, 'branches': list(BRANCHES), 'images': [], 'pairs': [],
        'separation': [], 'model': None, 'slot_model': None, 'reuse_pilot': reuse_pilot,
        'expected_images': selection['count'] * len(BRANCHES),
        'expected_predictions': selection['count'] * len(BRANCHES) * len(NAMES),
        'validation_or_test_images_used': False, 'ground_truth_modified': False,
        'sam_warmup_prompts': 0, 'timing_policy': 'Single-pass diagnostics. Cached times retain their original measurement; report fresh and reused counts separately.'}
    _save(run, record)
    write_json(pointer, {'run_directory': run.relative_to(root).as_posix(), 'signature': signature})
    return run


def validate_coverage(record, require_complete=True):
    frames = {f['id'] for f in record['selection']['frames']}
    expected_images = {(f, b) for f in frames for b in BRANCHES}
    expected_pairs = {(f, b, c) for f, b in expected_images for c in NAMES}
    image_keys = [(r['frame'], r['branch']) for r in record['images']]
    pair_keys = [(r['frame'], r['branch'], r['category_id']) for r in record['pairs']]
    if len(set(image_keys)) != len(image_keys) or not set(image_keys) <= expected_images:
        raise ValueError('Duplicate or unexpected prepared input')
    if len(set(pair_keys)) != len(pair_keys) or not set(pair_keys) <= expected_pairs:
        raise ValueError('Duplicate or unexpected prediction')
    if not {k[:2] for k in pair_keys} <= set(image_keys):
        raise ValueError('Prediction missing its prepared input')
    if require_complete and (set(image_keys) != expected_images or set(pair_keys) != expected_pairs):
        raise ValueError(f"Incomplete coverage: {len(pair_keys)}/{len(expected_pairs)} predictions; no full-dataset score exported")


def cache_mismatches(record, pilot):
    reasons = []
    for key in ('config', 'exposure_settings', 'reflection_settings', 'device'):
        if record[key] != pilot.get(key):
            reasons.append(key)
    for key in ('python', 'platform'):
        if record['environment'][key] != pilot['environment'][key]:
            reasons.append(key)
    for name, version in pilot['environment']['packages'].items():
        if record['environment']['packages'].get(name) != version:
            reasons.append('package:' + name)
    if (pilot.get('model') or {}).get('model_provenance') != record['sam_provenance']:
        reasons.append('model_provenance')
    current = {f['id']: f for f in record['selection']['frames']}
    for old in pilot['selection']['frames']:
        if old['id'] in current and old != current[old['id']]:
            reasons.append('input_or_GT:' + old['id'])
    return reasons


def import_pilot(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    pointer = root / record['settings']['pilot_pointer']
    if not record['reuse_pilot'] or not pointer.exists():
        print('Pilot reuse disabled or no local pilot available; missing predictions will run fresh.')
        return record
    old_run = local_run_from_pointer(root, pointer)
    if old_run is None:
        record['pilot_cache'] = {'status': 'unavailable_skipped', 'reason': 'The optional train20 raw run is not on this machine.'}
        _save(run, record)
        return record
    pilot = read_json(old_run / 'summary.json')
    reasons = cache_mismatches(record, pilot)
    if pilot.get('status') != 'complete':
        reasons.append('incomplete_pilot')
    if reasons:
        record['pilot_cache'] = {'status': 'incompatible_skipped', 'reasons': reasons}
        _save(run, record); print('Pilot cache skipped:', reasons)
        return record
    # The original run binds the preprocessing and inference implementations too.
    verify_sources(root, pilot); verify_outputs(old_run, pilot)
    if record['model'] is not None and not model_matches(record['model'], pilot['model']):
        raise ValueError('Pilot processor/model differs from this run')
    record['model'] = pilot['model']
    frames = {f['id'] for f in record['selection']['frames']}
    images = {(r['frame'], r['branch']) for r in record['images']}
    pairs = {(r['frame'], r['branch'], r['category_id']) for r in record['pairs']}
    provenance = {'source_run': old_run.relative_to(root).as_posix(), 'summary_sha256': sha256(old_run / 'summary.json')}
    for field, keys in [('images', images), ('pairs', pairs)]:
        for row in pilot[field]:
            key = (row['frame'], row['branch']) if field == 'images' else (row['frame'], row['branch'], row['category_id'])
            if row['frame'] not in frames or key in keys:
                continue
            name = row['file'] if field == 'images' else row['mask_file']
            _copy(old_run / name, run / name)
            record[field].append({**row, 'origin': 'train20_cache', 'cache_provenance': provenance})
            keys.add(key); _save(run, record)
    known = {r['frame'] for r in record['separation']}
    record['separation'] += [{**r, 'origin': 'train20_cache'} for r in pilot['separation']
                             if r['frame'] in frames and r['frame'] not in known]
    record['pilot_cache'] = {'status': 'verified_imported', **provenance,
        'predictions': sum(p['origin'] == 'train20_cache' for p in record['pairs'])}
    _save(run, record)
    print(f"Verified/copied {record['pilot_cache']['predictions']} pilot predictions; original pilot unchanged.")
    return record


def prepare_images(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record)
    done = {(r['frame'], r['branch']) for r in record['images']}
    models = {}
    try:
        record['status'] = 'preparing'; _save(run, record)
        for index, frame in enumerate(record['selection']['frames'], 1):
            missing = [b for b in BRANCHES if (frame['id'], b) not in done]
            if not missing:
                continue
            with Image.open(root / frame['rgb']) as im:
                rgb = np.asarray(im, dtype=np.float32) / np.float32(255)
            immutable = rgb.copy()
            background = None
            if any(b.startswith('lb_') for b in missing):
                tick = time.perf_counter()
                background, _, info = separate(rgb, record['reflection_settings']['li_brown'])
                record['separation'] = [r for r in record['separation'] if r['frame'] != frame['id']]
                record['separation'].append({'frame': frame['id'], 'seconds': time.perf_counter()-tick,
                    'iteration_trace': info['iteration_trace'], 'origin': 'fresh'})
            for branch in missing:
                diagnostics, captured = {}, []
                target = run / 'inputs' / f'{frame["id"]}__{branch}.png'
                tick = time.perf_counter()
                if branch == 'original':
                    result = rgb
                elif branch in ('a_global', 'b_local'):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always', RuntimeWarning)
                        y = rgb.astype(np.float64) @ LUMA
                        scalar = sum(rgb[..., i].astype(np.float64)*LUMA[i] for i in range(3))
                        error = float(np.abs(y-scalar).max())
                        if not np.isfinite(y).all() or error > 5e-16:
                            raise ValueError('Classical luma reference check failed')
                        cfg = next(b['config'] for b in record['exposure_settings']['branches'] if b['id'] == branch)
                        result, diagnostics = enhance_with_diagnostics(rgb, cfg)
                    captured = sorted({str(w.message) for w in caught})
                    diagnostics['luma_reference_max_abs_error'] = error
                elif branch.startswith('lb_'):
                    result = blend(rgb, background, .5 if branch == 'lb_half' else 1.)
                elif branch == 'exposure_slot':
                    if branch not in models:
                        model = ExposureSlot(root, record['device'], record['slot_settings'])
                        if record['slot_model'] is not None and record['slot_model'] != model.details:
                            raise ValueError('Exposure-slot model/backend changed')
                        record['slot_model'] = model.details
                        record['slot_backend_check'] = backend_check(root, model)
                        models[branch] = model
                    tick = time.perf_counter()
                    result, diagnostics = models[branch].enhance(rgb)
                elif branch == 'reflection_ai':
                    if branch not in models:
                        model = ReflectionAI(root, record['device'], record['ai_settings'])
                        if record['ai_model'] is not None and record['ai_model'] != model.details:
                            raise ValueError('AI reflection model/backend changed')
                        record['ai_model'] = model.details
                        record['ai_backend_check'] = ai_backend_check(root, model)
                        models[branch] = model
                    tick = time.perf_counter()
                    result, diagnostics = models[branch].enhance(rgb)
                else:
                    raise ValueError(f'Unknown branch: {branch}')
                seconds = 0. if branch == 'original' else time.perf_counter()-tick
                if result.shape != rgb.shape or result.dtype != np.float32 or not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
                    raise ValueError('Invalid preprocessing pixels/grid')
                np.testing.assert_array_equal(rgb, immutable)
                if branch == 'original':
                    _copy(root / frame['rgb'], target)
                else:
                    _png(target, np.rint(result*255).clip(0,255).astype(np.uint8))
                record['images'].append({'frame': frame['id'], 'branch': branch,
                    'file': target.relative_to(run).as_posix(), 'sha256': sha256(target),
                    'preprocessing_seconds': seconds, 'diagnostics': diagnostics,
                    'warnings': captured, 'origin': 'fresh'})
                done.add((frame['id'], branch)); _save(run, record)
            print(f"Prepared {index}/{record['selection']['count']} frames; {len(done)}/{record['expected_images']} inputs", flush=True)
        record['status'] = 'images_ready'; _save(run, record)
        return record
    except BaseException as exc:
        record.update(status='preparation_interrupted', error_type=type(exc).__name__); _save(run, record)
        raise
    finally:
        # Release every enhancement model's device memory before SAM 3 is loaded.
        for model in models.values():
            if hasattr(model, 'release'):
                model.release()
        models.clear()
        _cleanup(record['device'])


def run_inference(root, run, model_dir):
    import torch
    from transformers.utils import logging as hf_logging
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record, False)
    if len(record['images']) != record['expected_images']:
        raise ValueError('Complete preprocessing first')
    if len(record['pairs']) == record['expected_predictions']:
        print('All predictions verified; zero new SAM calls.'); return record
    device = record['device']
    torch.set_num_threads(4); hf_logging.set_verbosity_error()
    model = None
    try:
        record['status'] = 'loading_sam'; _save(run, record)
        model = Sam3Segmenter(Path(model_dir), record['config'], device)
        if model.provenance != record['sam_provenance'] or (record['model'] is not None and not model_matches(model.details, record['model'])):
            raise ValueError('SAM checkpoint/processor/backend differs from cached predictions')
        record.update(model=model.details, status='running'); _save(run, record)
        done = {(p['frame'], p['branch'], p['category_id']) for p in record['pairs']}
        for row in record['images']:
            if all((row['frame'], row['branch'], c) in done for c in NAMES):
                continue
            with Image.open(run / row['file']) as im:
                image = im.convert('RGB')
            for category, prompt in NAMES.items():
                key = (row['frame'], row['branch'], category)
                if key in done:
                    continue
                model.synchronize(); tick = time.perf_counter()
                inputs = model.processor(images=image, text=prompt, return_tensors='pt').to(device)
                with torch.inference_mode():
                    outputs = model.model(**inputs)
                    chunks = list(postprocess_chunks(model.processor, outputs, image.height, image.width, record['config']))
                masks = np.concatenate([c[0] for c in chunks])
                boxes = np.concatenate([c[1] for c in chunks])
                scores = np.concatenate([c[2] for c in chunks])
                model.synchronize(); seconds = time.perf_counter()-tick
                target = run / 'masks' / f'{row["frame"]}__{row["branch"]}__{category}.npz'
                tmp = target.with_name(target.name+'.tmp')
                with tmp.open('wb') as stream:
                    np.savez_compressed(stream, masks=masks, scores=scores.astype(np.float32),
                        boxes_xyxy=boxes.astype(np.float32), category_ids=np.full(len(scores), category, np.int32))
                tmp.replace(target)
                record['pairs'].append({'frame': row['frame'], 'branch': row['branch'], 'category_id': category,
                    'prompt': prompt, 'input_sha256': row['sha256'], 'mask_file': target.relative_to(run).as_posix(),
                    'mask_sha256': sha256(target), 'candidate_count': len(scores),
                    'accepted_count': int((scores >= record['config']['display_threshold']).sum()),
                    'seconds': seconds, 'origin': 'fresh'})
                done.add(key); _save(run, record)
                message = f"{len(done)}/{record['expected_predictions']} {row['frame']} {row['branch']} {prompt}: {seconds:.2f}s"
                with (run / 'progress.log').open('a') as log:
                    log.write(message+'\n')
                print(message, flush=True)
                del inputs, outputs, chunks, masks, boxes, scores
                _cleanup(device)
        validate_coverage(record)
        record['status'] = 'inference_complete'; _save(run, record)
        return record
    except BaseException as exc:
        record.update(status='inference_interrupted', error_type=type(exc).__name__); _save(run, record)
        raise
    finally:
        del model
        _cleanup(device)


def evaluate_run(root, run):
    """Require exact coverage, then pool confusion matrices; resumable per image/branch."""
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record)
    pairs = {(p['frame'], p['branch'], p['category_id']): p for p in record['pairs']}
    totals = {b: np.zeros((5,5), np.int64) for b in BRANCHES}
    sequence_totals = defaultdict(lambda: np.zeros((5,5), np.int64))
    per_image, supports, semantic_files = [], [], []
    for index, frame in enumerate(record['selection']['frames'], 1):
        with Image.open(root / frame['labelTrainIds']) as im:
            labels = np.asarray(im)
        if labels.shape != (frame['height'], frame['width']):
            raise ValueError('GT grid differs from the native input')
        target, valid = project_target(labels)
        supports.append({'frame': frame['id'], 'sequence': frame['sequence'],
            'valid_pixels': int(valid.sum()), 'ignored_pixels': int((~valid).sum()),
            **{name: int((target == c).sum()) for c, name in NAMES.items()}})
        for branch in BRANCHES:
            path = run / 'semantic' / f'{frame["id"]}__{branch}.png'
            receipt = path.with_suffix('.json')
            inputs = [pairs[(frame['id'], branch, c)] for c in NAMES]
            signature = _fingerprint({'GT': frame['labelTrainIds_sha256'],
                'predictions': [p['mask_sha256'] for p in inputs],
                'run_signature': record['signature']})
            if receipt.exists():
                scored = read_json(receipt)
                if scored['signature'] != signature or sha256(path) != scored['semantic_sha256']:
                    raise ValueError('Scoring checkpoint changed')
                counts = np.asarray(scored['confusion_matrix'], dtype=np.int64)
            else:
                prediction = np.zeros(target.shape, np.uint8)
                best = np.full(target.shape, -np.inf, np.float32)
                for pair in inputs:
                    with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                        scores = data['scores']
                        if not np.all(data['category_ids'] == pair['category_id']):
                            raise ValueError('Prediction category metadata mismatch')
                        masks = data['masks']
                        if masks.shape != (len(scores), *target.shape) or masks.dtype != bool:
                            raise ValueError('Native prediction grid mismatch')
                        keep = scores >= record['config']['display_threshold']
                        selected, accepted_scores = masks[keep], scores[keep]
                        del masks
                    merge_instances(prediction, best, selected, accepted_scores, pair['category_id'],
                                    record['config']['display_threshold'])
                    del selected, accepted_scores
                counts = confusion_counts(prediction, target, valid)
                for c in NAMES:
                    assert counts[c,c] == int((valid & (target == c) & (prediction == c)).sum())
                    assert counts[:,c].sum() == int((valid & (prediction == c)).sum())
                    assert counts[c,:].sum() == int((valid & (target == c)).sum())
                _png(path, prediction)
                scored = {'signature': signature, 'confusion_matrix': counts.tolist(),
                    'semantic_sha256': sha256(path), 'independent_boolean_check': True}
                write_json(receipt, scored)
            if counts.shape != (5,5) or counts.sum() != valid.sum() or np.any(counts < 0):
                raise ValueError('Invalid scoring checkpoint counts')
            totals[branch] += counts
            sequence_totals[(frame['sequence'], branch)] += counts
            scores = scores_from_confusion(counts)
            per_image.append({'frame': frame['id'], 'sequence': frame['sequence'], 'branch': branch,
                'mIoU': scores['mIoU'], 'classes_with_union': scores['classes_with_union'],
                **{name+'_IoU': row['IoU'] for name,row in scores['per_class'].items()}})
            semantic_files.append({'frame': frame['id'], 'branch': branch,
                'file': path.relative_to(run).as_posix(), 'sha256': scored['semantic_sha256']})
        print(f"Scored {index}/{record['selection']['count']} frames", flush=True)
    results = {b: scores_from_confusion(totals[b]) for b in BRANCHES}
    baseline = results['original']['mIoU']
    rows = []
    for branch in BRANCHES:
        result = results[branch]
        times = [p['seconds'] for p in record['pairs'] if p['branch'] == branch]
        prep = [p['preprocessing_seconds'] for p in record['images'] if p['branch'] == branch]
        sep = sum(r['seconds'] for r in record['separation']) if branch.startswith('lb_') else 0.
        rows.append({'branch': branch, 'images': record['selection']['count'],
            'mIoU_percent': None if result['mIoU'] is None else result['mIoU']*100,
            'delta_vs_original_pp': None if baseline is None or result['mIoU'] is None else (result['mIoU']-baseline)*100,
            **{name+'_IoU_percent': None if r['IoU'] is None else r['IoU']*100 for name,r in result['per_class'].items()},
            'classes_with_union': result['classes_with_union'],
            'mean_SAM_seconds_per_image': sum(times)/record['selection']['count'],
            'mean_preprocessing_seconds_per_image': (sum(prep)+sep)/record['selection']['count'],
            'reused_predictions': sum(p['origin'] == 'train20_cache' and p['branch'] == branch for p in record['pairs'])})
    metrics = {'status': 'complete', 'scope': 'implementation_smoke_only' if record['smoke'] else 'full_night_train400',
        'images': record['selection']['count'], 'run_directory': run.relative_to(root).as_posix(),
        'selection_sha256': sha256(root / record['settings']['selection']), 'signature': record['signature'],
        'results': results, 'summary': rows, 'per_image': per_image, 'ground_truth_support': supports,
        'per_sequence': {s: {b: scores_from_confusion(sequence_totals[(s,b)]) for b in BRANCHES}
                         for s in sorted({f['sequence'] for f in record['selection']['frames']})},
        'semantic_files': semantic_files, 'class_mapping': TRAIN_IDS,
        'metric': 'Pooled four-project-class semantic IoU/mIoU, not instance AP or official 19-class performance.',
        'settings': record['settings'], 'baseline': record['config'],
        'sign_scope': 'Broad sign prompt against traffic-sign GT; retain this mismatch in reporting.',
        'zero_union': 'N/A, excluded from mean; predictions without GT contribute FP and IoU=0.',
        'timing_policy': record['timing_policy'], 'model': record['model'], 'environment': record['environment'],
        'coverage': {'predictions': len(record['pairs']), 'inputs': len(record['images']),
            'fresh_predictions': sum(p['origin']=='fresh' for p in record['pairs']),
            'reused_predictions': sum(p['origin']=='train20_cache' for p in record['pairs'])},
        'verification': {'exact_coverage': True, 'native_grid': True, 'all_input_and_prediction_hashes': True,
            'sources_unchanged': True, 'independent_boolean_counts': True, 'validation_or_test_used': False}}
    verify_sources(root, record)
    write_json(run / 'metrics.json', metrics)
    public = root / record['public_directory']
    for filename, data in [('summary.csv',rows), ('per_image.csv',per_image), ('ground_truth_support.csv',supports)]:
        _write_csv(run / filename, data); _copy(run / filename, public / filename)
    _copy(run / 'metrics.json', public / 'metrics.json')
    write_json(public / 'selection.json', record['selection'])
    record.update(status='complete', metrics_sha256=sha256(run / 'metrics.json')); _save(run, record)
    return metrics


def render_figures(root, run, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    public = root / record['public_directory'] / 'figures'; public.mkdir(exist_ok=True)
    title = 'Two-image implementation check' if record['smoke'] else 'ACDC night/train: all 400 images'
    labels = [LABELS[b] for b in BRANCHES]
    if [r['branch'] for r in metrics['summary']] != list(BRANCHES):
        raise ValueError('Metric rows do not match the branch order')
    fig, axes = plt.subplots(1,2,figsize=(15,5.5),constrained_layout=True)
    values = [r['mIoU_percent'] for r in metrics['summary']]
    bars = axes[0].bar(labels, values, color=[COLORS[b] for b in BRANCHES])
    axes[0].bar_label(bars, fmt='%.2f', padding=3)
    axes[0].set(ylabel='Pooled mIoU (%)', ylim=(0,100),title=title)
    axes[0].tick_params(axis='x',rotation=25)
    matrix = np.array([[metrics['results'][b]['per_class'][n]['IoU'] for n in NAMES.values()] for b in BRANCHES], dtype=float)*100
    heat = axes[1].imshow(matrix,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    axes[1].set_xticks(range(4),['Car','Building','Traffic light','Traffic sign*']); axes[1].tick_params(axis='x',rotation=20)
    axes[1].set_yticks(range(len(BRANCHES)),labels); axes[1].set_title('Pooled per-class IoU (%)')
    for i in range(len(BRANCHES)):
        for j in range(4):
            axes[1].text(j,i,f'{matrix[i,j]:.1f}' if np.isfinite(matrix[i,j]) else 'N/A',ha='center',va='center',
                         color='white' if matrix[i,j]>60 else '#172b3a')
    fig.colorbar(heat,ax=axes[1],fraction=.035)
    aggregate=public/'aggregate_metrics.png';fig.savefig(aggregate,dpi=140);plt.close(fig)
    chosen = {}
    for frame in record['selection']['frames']:
        chosen.setdefault(frame['sequence'], frame)
    examples=[]
    for sequence,frame in chosen.items():
        panels=1+len(BRANCHES); columns=4
        fig,axes=plt.subplots(-(-panels//columns),columns,figsize=(18,3.25*-(-panels//columns)+.6))
        axes=axes.ravel()
        with Image.open(root/frame['labelTrainIds']) as im:
            target,valid=project_target(np.asarray(im))
        paths=[root/frame['rgb']]+[run/'inputs'/f'{frame["id"]}__{b}.png' for b in BRANCHES]
        for i,path in enumerate(paths):
            pred=target if i==0 else np.asarray(Image.open(run/'semantic'/f'{frame["id"]}__{BRANCHES[i-1]}.png'))
            with Image.open(path) as im:
                pixels=np.array(_overlay(im,pred))
            pixels[~valid]=140
            axes[i].imshow(pixels)
            if i==0:
                label='Semantic GT | gray = ignored'
            else:
                row=next(r for r in metrics['per_image'] if r['frame']==frame['id'] and r['branch']==BRANCHES[i-1])
                score='N/A' if row['mIoU'] is None else f"{row['mIoU']*100:.2f}%"
                label=f"{labels[i-1]} | image mIoU {score}\n({row['classes_with_union']} classes in mean)"
            axes[i].set_title(label,fontsize=10)
        # GT + every method fills the grid, so the legend sits below it as a caption.
        fig.text(.5,.012,'First train frame in sequence · No result-based selection · Car: cyan | Building: gold | '
                 'Traffic light: pink | Sign: green · Single-image scores are diagnostic',ha='center',fontsize=11)
        for ax in axes: ax.set_axis_off()
        fig.suptitle(f'{frame["id"]} | {title}',fontsize=15)
        fig.tight_layout(rect=(0,.04,1,.94))
        path=public/f'{sequence}_comparison.png';fig.savefig(path,dpi=120);plt.close(fig)
        examples.append(path.relative_to(root).as_posix())
    output={'aggregate':aggregate.relative_to(root).as_posix(),'examples':examples}
    write_json(root/record['public_directory']/'figures.json',output)
    return output
