"""Seven frozen methods on the versioned self-collected57 release, with five prompts.

The ACDC runner and its four-class baseline are deliberately unchanged. Image
preparation follows its seven-branch implementation; this runner owns five-class
inference, coverage, package verification, polygon GT and group-level scoring.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import copy
import time
import warnings

import numpy as np
from PIL import Image

from evaluation.semantic import (polygon_unions, resolve_polygon_unions, project_labels,
    merge_predictions, confusion_counts, scores_from_confusion)
from gary.reflection.ai import ReflectionAI, check_assets as check_ai_assets, backend_check as ai_backend_check
from gary.reflection.li_brown import blend, separate
from mutual.acdc_benchmark import _fingerprint, _write_csv, verify_sources
from mutual.acdc_train400 import (BRANCHES, LABELS, COLORS, IMPLEMENTATIONS as ACDC_IMPLEMENTATIONS,
    _copy, _png, _save, _cleanup, _environment, _runtime_key, model_matches, local_run_from_pointer)
from sam3_baseline.categories import PROMPTS, LABEL_SCHEMA, TREE_PROMPTS, TREE_LABEL_SCHEMA
from sam3_baseline.common import read_json, sha256, write_json
from sam3_baseline.model import Sam3Segmenter, check_model_files, postprocess_chunks, validate_config
from scripts.dataset_package import verify as verify_package
from yun_tong.exposure.classical import enhance_with_diagnostics, LUMA
from yun_tong.exposure.slot import ExposureSlot, check_assets, select_device, backend_check

CONFIG = 'mutual/configs/self_collected57.json'
PUBLIC = 'mutual/results/self_collected57'
NAMES = dict(enumerate(TREE_PROMPTS, 1))
GROUPS = ('road_windshield', 'helicopter_demo')
IMPLEMENTATIONS = (*ACDC_IMPLEMENTATIONS, 'mutual/self_collected57.py',
    'evaluation/semantic.py', 'evaluation/mask_ap.py', 'scripts/dataset_package.py',
    'sam3_baseline/categories.py')


def five_class_config(root):
    """Opt into tree only for this task; the shared model loader stays unchanged."""
    settings = read_json(Path(root) / CONFIG)
    base = read_json(Path(root) / settings['baseline_config'])
    validate_config(base)
    task = read_json(Path(root) / settings['task_config'])
    if task != {**base, 'prompts': TREE_PROMPTS, 'label_schema': TREE_LABEL_SCHEMA}:
        raise ValueError('Five-class task must differ from the pinned baseline only by tree/schema')
    return task


def load_segmenter(model_dir, config, device):
    """Load the same SAM weights, then explicitly bind the independent five-prompt task.

    SAM model initialization does not depend on the prompt list. Its historical
    loader validates the four-class baseline; query execution below uses NAMES,
    and both the actual five-prompt config and model task metadata are recorded.
    """
    if config['prompts'] != TREE_PROMPTS or config['label_schema'] != TREE_LABEL_SCHEMA:
        raise ValueError('Self-collected inference requires the five-class task')
    base = {**config, 'prompts': PROMPTS, 'label_schema': LABEL_SCHEMA}
    validate_config(base)
    model = Sam3Segmenter(Path(model_dir), base, device)
    model.config = copy.deepcopy(config)
    model.details = {**model.details, 'task_prompts': list(TREE_PROMPTS), 'task_label_schema': TREE_LABEL_SCHEMA}
    return model


def inspect_dataset(root):
    """CPU-only verification of the exact Drive v1 package and committed membership."""
    root = Path(root).resolve()
    settings = read_json(root / CONFIG)
    dataset = (root / settings['dataset_directory']).resolve()
    if not dataset.is_relative_to(root / 'data/external'):
        raise ValueError('Place the immutable release under data/external/')
    if not (dataset / 'dataset.json').is_file():
        raise FileNotFoundError('Extract self_collected57_v1.zip to data/external/self_collected57_v1/; see Issue #1.')
    if sha256(dataset / 'checksums.json') != settings['release_checksums_sha256']:
        raise ValueError('Package checksums differ from the frozen Drive v1 release')
    report = verify_package(dataset)
    receipt = read_json(root / settings['release_receipt'])
    active = read_json(root / settings['active_manifest'])
    manifest = read_json(dataset / 'dataset.json')
    if (report['release'] != 'self_collected57_v1' or report['images'] != 57 or report['annotations'] != 524
            or report['scene_counts'] != {'road_windshield': 41, 'helicopter_demo': 16}
            or sha256(dataset / 'annotations.coco.json') != receipt['annotation_sha256']
            or sha256(root / settings['active_manifest']) != receipt['source_manifest_sha256']
            or manifest['source_manifest_sha256'] != receipt['source_manifest_sha256']):
        raise ValueError('Release, annotations, groups or committed membership changed')
    task = read_json(dataset / 'task.json')
    original = {r['file_name']: r for r in active['images']}
    review = {r['file_name']: r for r in read_json(dataset / 'review.json')['images']}
    frames = []
    for row in sorted(task['images'], key=lambda r: r['file_name']):
        prior = original[row['file_name']]
        if any(row[k] != prior[k] for k in ('sha256', 'scene_type', 'split', 'clip_id')):
            raise ValueError('Package differs from the frozen membership/group metadata')
        if (row['scene_type'], row['split']) not in {('road_windshield', 'development'), ('helicopter_demo', 'demo')}:
            raise ValueError('Unexpected self-collected scene/split')
        path = dataset / 'images' / row['file_name']
        with Image.open(path) as im:
            if im.mode != 'RGB' or im.size != (row['width'], row['height']):
                raise ValueError('Unexpected image mode/native grid')
        frames.append({'id': Path(row['file_name']).stem, 'image_id': row['id'],
            'file_name': row['file_name'], 'rgb': path.relative_to(root).as_posix(),
            'rgb_sha256': row['sha256'], 'width': row['width'], 'height': row['height'],
            'sequence': row['clip_id'], 'scene_type': row['scene_type'], 'split': row['split'],
            'review_status': review[row['file_name']]['status']})
    if len({f['id'] for f in frames}) != 57:
        raise ValueError('Require all 57 unique image IDs')
    selection = {'dataset': 'self_collected57_v1', 'count': 57, 'frames': frames,
        'annotation_sha256': receipt['annotation_sha256'],
        'sampling': 'All finalized 57 images. Road development and helicopter demo reported separately.',
        'human_review_status': report['human_review_status']}
    return {'settings': settings, 'selection': selection, 'release': report,
        'dataset_directory': dataset.relative_to(root).as_posix()}


def selected_frames(selection, smoke):
    if not smoke:
        return copy.deepcopy(selection)
    frames = [next(f for f in selection['frames'] if f['scene_type'] == g) for g in GROUPS]
    return {**selection, 'count': 2, 'frames': frames,
        'sampling': 'First filename-sorted image in each scene group; implementation check only.'}


def convert_targets(root, run, selection, settings):
    """Derive labels without changing annotations/review and without any predictions."""
    root, run = Path(root), Path(run)
    dataset = root / settings['dataset_directory']
    coco = read_json(dataset / 'annotations.coco.json')
    annotations = defaultdict(list)
    for item in coco['annotations']:
        annotations[item['image_id']].append(item)
    (run / 'targets').mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in selection['frames']:
        unions, instances = polygon_unions(annotations[frame['image_id']], frame['height'], frame['width'], NAMES)
        labels, audit = resolve_polygon_unions(unions, settings['foreground_classes'], settings['background_classes'])
        path = run / 'targets' / frame['file_name']
        _png(path, labels)
        rows.append({'frame': frame['id'], 'scene_type': frame['scene_type'], 'sequence': frame['sequence'],
            'file': path.relative_to(run).as_posix(), 'sha256': sha256(path),
            'review_status': frame['review_status'], 'instances_per_class': instances, **audit})
    report = {'status': 'converted_provisional', 'images': len(rows), 'rows': rows,
        'annotation_sha256': selection['annotation_sha256'], 'policy': settings['gt_overlap_policy'],
        'model_predictions_used': False, 'annotations_or_review_modified': False,
        'human_review_status': selection['human_review_status']}
    write_json(run / 'gt_conversion.json', report)
    return report


def prepare_run(root, model_dir, device='auto', force_new=False, smoke=True):
    root = Path(root).resolve()
    data = inspect_dataset(root); settings = data['settings']
    if settings['branches'] != list(BRANCHES):
        raise ValueError('Self-collected branch set must match the seven-method protocol')
    config = five_class_config(root)
    selection = selected_frames(data['selection'], smoke)
    slot = read_json(root / settings['slot_config']); check_assets(root, slot)
    ai = read_json(root / settings['ai_config']); check_ai_assets(root, ai)
    model = check_model_files(Path(model_dir)); resolved = select_device(device)
    env = _environment()
    paths = [CONFIG, *IMPLEMENTATIONS, *(settings[k] for k in (
        'baseline_config', 'task_config', 'release_receipt', 'active_manifest',
        'exposure_config', 'reflection_config', 'slot_config', 'ai_config'))]
    paths += [slot['checkpoint']['relative_path']]
    paths += [slot['source']['directory'] + '/' + n for n in slot['source']['files']]
    paths += [ai['checkpoints']['directory'] + '/' + n for n in ai['checkpoints']['files']]
    paths += [ai['source']['directory'] + '/' + n for n in ai['source']['files']]
    paths += [settings['dataset_directory'] + '/' + n for n in
              ('checksums.json', 'dataset.json', 'task.json', 'review.json', 'annotations.coco.json')]
    paths += [f['rgb'] for f in selection['frames']]
    protected = {p: sha256(root / p) for p in paths}
    signature = _fingerprint({'protected': protected, 'selection': selection, 'config': config,
        'runtime': _runtime_key(env), 'model': model, 'device': resolved, 'smoke': smoke})
    area = 'self_collected57_smoke' if smoke else 'self_collected57'
    public = root / ('outputs/mutual/self_collected57_smoke' if smoke else PUBLIC)
    public.mkdir(parents=True, exist_ok=True)
    pointer = public / 'latest_run.json'
    prior = local_run_from_pointer(root, pointer) if not force_new else None
    if prior is not None:
        record = read_json(prior / 'summary.json')
        if record['signature'] != signature:
            raise ValueError('Code/settings/data/backend changed; preserve this run and set FORCE_NEW_RUN=True')
        verify_sources(root, record); verify_outputs(prior, record); validate_coverage(record, False)
        print(f"Resuming {len(record['pairs'])}/{record['expected_predictions']} predictions")
        return prior
    run = root / 'outputs/mutual' / area / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    for folder in ('inputs', 'masks', 'semantic', 'figures'):
        (run / folder).mkdir(parents=True)
    conversion = convert_targets(root, run, selection, settings)
    record = {'status': 'initialized', 'signature': signature, 'smoke': smoke,
        'public_directory': public.relative_to(root).as_posix(), 'selection': selection,
        'settings': settings, 'config': config, 'branches': list(BRANCHES),
        'exposure_settings': read_json(root / settings['exposure_config']),
        'reflection_settings': read_json(root / settings['reflection_config']),
        'slot_settings': slot, 'ai_settings': ai, 'slot_model': None, 'ai_model': None,
        'environment': env, 'device': resolved, 'sam_provenance': model, 'model': None,
        'protected_sha256': protected, 'images': [], 'pairs': [], 'separation': [],
        'targets': conversion['rows'], 'gt_conversion_sha256': sha256(run / 'gt_conversion.json'),
        'expected_images': selection['count'] * len(BRANCHES),
        'expected_predictions': selection['count'] * len(BRANCHES) * len(NAMES),
        'ground_truth_modified': False, 'acdc_data_used': False, 'sam_warmup_prompts': 0,
        'timing_policy': 'Single-pass diagnostics without SAM warmup; enhancement backend checks excluded. No cross-run cache import.'}
    _save(run, record)
    write_json(pointer, {'run_directory': run.relative_to(root).as_posix(), 'signature': signature})
    print(f"Prepared run: {selection['count']} frames, {record['expected_images']} inputs, {record['expected_predictions']} predictions")
    return run


def validate_coverage(record, require_complete=True):
    frames = record['selection']['frames']
    ids = {f['id'] for f in frames}
    if len(ids) != len(frames) or record['selection']['count'] != len(ids):
        raise ValueError('Duplicate/missing frame IDs')
    if record['branches'] != list(BRANCHES) or record['config']['prompts'] != TREE_PROMPTS:
        raise ValueError('Require seven branches and five prompts including tree')
    expected_images = {(f, b) for f in ids for b in BRANCHES}
    expected_pairs = {(f, b, c) for f, b in expected_images for c in NAMES}
    images = [(r['frame'], r['branch']) for r in record['images']]
    pairs = [(p['frame'], p['branch'], p['category_id']) for p in record['pairs']]
    targets = [t['frame'] for t in record['targets']]
    if len(set(targets)) != len(targets) or set(targets) != ids:
        raise ValueError('Require one verified semantic target per image')
    if len(set(images)) != len(images) or not set(images) <= expected_images:
        raise ValueError('Duplicate or unexpected prepared input')
    if len(set(pairs)) != len(pairs) or not set(pairs) <= expected_pairs:
        raise ValueError('Duplicate or unexpected prediction')
    if not {p[:2] for p in pairs} <= set(images):
        raise ValueError('Prediction missing its prepared input')
    if any(p['prompt'] != NAMES[p['category_id']] for p in record['pairs']):
        raise ValueError('Prediction prompt/category mismatch')
    if (record['expected_images'], record['expected_predictions']) != (len(expected_images), len(expected_pairs)):
        raise ValueError('Incorrect expected coverage')
    if require_complete and (set(images) != expected_images or set(pairs) != expected_pairs):
        raise ValueError('Incomplete five-prompt coverage; no full-dataset score exported')


def verify_outputs(run, record):
    validate_coverage(record, False)
    run = Path(run)
    for row in [*record['images'], *record['targets']]:
        path = (run / row['file']).resolve()
        if not path.is_relative_to(run.resolve()) or sha256(path) != row['sha256']:
            raise ValueError('Prepared input or semantic GT changed')
    if sha256(run / 'gt_conversion.json') != record['gt_conversion_sha256']:
        raise ValueError('GT conversion audit changed')
    inputs = {(r['frame'], r['branch']): r for r in record['images']}
    for pair in record['pairs']:
        path = (run / pair['mask_file']).resolve()
        if (not path.is_relative_to(run.resolve()) or sha256(path) != pair['mask_sha256']
                or pair['input_sha256'] != inputs[(pair['frame'], pair['branch'])]['sha256']):
            raise ValueError('Prediction/input provenance changed')


# Seven-branch pixel operations and SAM query execution follow the verified
# train400 implementation. Local five-class validation/scoring is used here.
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
        model = load_segmenter(model_dir, record['config'], device)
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


def _scores(counts):
    return scores_from_confusion(counts, NAMES)


def evaluate_run(root, run):
    """Score exact five-prompt coverage; keep road/demo totals separate."""
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record)
    targets = {r['frame']: r for r in record['targets']}
    pairs = {(p['frame'], p['branch'], p['category_id']): p for p in record['pairs']}
    totals = defaultdict(lambda: np.zeros((6, 6), np.int64))
    clips = defaultdict(lambda: np.zeros((6, 6), np.int64))
    per_image, support, semantic_files = [], [], []
    for frame in record['selection']['frames']:
        gt = targets[frame['id']]
        with Image.open(run / gt['file']) as im:
            labels = np.asarray(im)
        if labels.shape != (frame['height'], frame['width']):
            raise ValueError('Semantic target is not on the native grid')
        target, valid = project_labels(labels, {c: c for c in NAMES}, range(6))
        support.append({'frame': frame['id'], 'scene_type': frame['scene_type'], 'sequence': frame['sequence'],
            'review_status': frame['review_status'], 'valid_pixels': int(valid.sum()),
            'ignored_pixels': int((~valid).sum()),
            **{name: int((valid & (target == c)).sum()) for c, name in NAMES.items()}})
        for branch in BRANCHES:
            path = run / 'semantic' / f'{frame["id"]}__{branch}.png'
            receipt = path.with_suffix('.json')
            inputs = [pairs[(frame['id'], branch, c)] for c in NAMES]
            signature = _fingerprint({'GT': gt['sha256'], 'predictions': [p['mask_sha256'] for p in inputs],
                'run_signature': record['signature']})
            scored = None
            if receipt.exists():
                scored = read_json(receipt)
                if scored['signature'] != signature or sha256(path) != scored['semantic_sha256']:
                    raise ValueError('Scoring checkpoint changed')
                with Image.open(path) as im:
                    prediction = np.asarray(im)
            else:
                prediction = np.zeros(target.shape, np.uint8)
                best = np.full(target.shape, -np.inf, np.float32)
                for pair in inputs:
                    with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                        masks, scores = data['masks'], data['scores']
                        if (scores.ndim != 1 or data['category_ids'].shape != scores.shape
                                or not np.all(data['category_ids'] == pair['category_id'])
                                or len(scores) != pair['candidate_count']):
                            raise ValueError('Prediction category/count metadata mismatch')
                        merge_predictions(prediction, best, masks, scores, pair['category_id'],
                                          record['config']['display_threshold'])
                _png(path, prediction)
            counts = confusion_counts(prediction, target, valid, len(NAMES))
            # Recheck saved semantic maps as well as freshly merged masks.
            for c in NAMES:
                if (counts[c, c] != int((valid & (target == c) & (prediction == c)).sum())
                        or counts[:, c].sum() != int((valid & (prediction == c)).sum())
                        or counts[c, :].sum() != int((valid & (target == c)).sum())):
                    raise ValueError('Independent boolean counts disagree')
            if scored and scored['confusion_matrix'] != counts.tolist():
                raise ValueError('Saved confusion counts disagree with semantic pixels')
            write_json(receipt, {'signature': signature, 'confusion_matrix': counts.tolist(),
                'semantic_sha256': sha256(path), 'independent_boolean_check': True})
            for group in (frame['scene_type'], 'all57_supplementary'):
                totals[(group, branch)] += counts
            clips[(frame['sequence'], branch)] += counts
            score = _scores(counts)
            per_image.append({'frame': frame['id'], 'scene_type': frame['scene_type'], 'sequence': frame['sequence'],
                'branch': branch, 'mIoU': score['mIoU'], 'classes_with_union': score['classes_with_union'],
                **{name + '_IoU': v['IoU'] for name, v in score['per_class'].items()}})
            semantic_files.append({'frame': frame['id'], 'branch': branch,
                'file': path.relative_to(run).as_posix(), 'sha256': sha256(path)})
        print(f"Scored {frame['id']}: all seven methods / five classes", flush=True)
    results, summary, per_class = {}, [], []
    frames = record['selection']['frames']
    for group in (*GROUPS, 'all57_supplementary'):
        ids = {f['id'] for f in frames if group == 'all57_supplementary' or f['scene_type'] == group}
        if not ids:
            continue
        results[group] = {b: _scores(totals[(group, b)]) for b in BRANCHES}
        baseline = results[group]['original']['mIoU']
        for branch, score in results[group].items():
            value = score['mIoU']
            seconds = sum(p['seconds'] for p in record['pairs'] if p['branch'] == branch and p['frame'] in ids)
            prep = sum(p['preprocessing_seconds'] for p in record['images'] if p['branch'] == branch and p['frame'] in ids)
            if branch.startswith('lb_'):
                prep += sum(s['seconds'] for s in record['separation'] if s['frame'] in ids)
            summary.append({'group': group, 'branch': branch, 'images': len(ids),
                'mIoU_percent': None if value is None else value * 100,
                'delta_vs_original_pp': None if value is None or baseline is None else (value - baseline) * 100,
                'classes_with_union': score['classes_with_union'],
                **{n + '_IoU_percent': None if v['IoU'] is None else v['IoU'] * 100 for n, v in score['per_class'].items()},
                'mean_SAM_seconds_per_image': seconds / len(ids), 'mean_preprocessing_seconds_per_image': prep / len(ids)})
            per_class.extend({'group': group, 'branch': branch, 'class': name, **values}
                             for name, values in score['per_class'].items())
    metrics = {'status': 'complete', 'gt_status': 'provisional_literal_polygons',
        'scope': 'implementation_smoke_only' if record['smoke'] else 'self_collected57_development_and_demo',
        'images': len(frames), 'run_directory': run.relative_to(root).as_posix(), 'signature': record['signature'],
        'selection': record['selection'], 'results': results, 'summary': summary, 'per_image': per_image,
        'per_class': per_class, 'ground_truth_support': support, 'semantic_files': semantic_files,
        'per_clip': {c: {b: _scores(clips[(c, b)]) for b in BRANCHES} for c in sorted({f['sequence'] for f in frames})},
        'settings': record['settings'], 'config': record['config'], 'model': record['model'],
        'environment': record['environment'], 'timing_policy': record['timing_policy'],
        'preprocessing': {k: record.get(k) for k in ('exposure_settings', 'reflection_settings', 'slot_settings',
            'ai_settings', 'slot_model', 'ai_model', 'slot_backend_check', 'ai_backend_check')},
        'coverage': {'inputs': len(record['images']), 'predictions': len(record['pairs']),
            'fresh_predictions': len(record['pairs']), 'imported_predictions': 0},
        'verification': {'exact_five_prompt_coverage': True, 'native_grid': True,
            'all_input_prediction_target_hashes': True, 'independent_boolean_counts': True,
            'annotations_or_review_modified': False, 'ACDC_used': False}}
    verify_sources(root, record)
    write_json(run / 'metrics.json', metrics)
    public = root / record['public_directory']; public.mkdir(parents=True, exist_ok=True)
    for name, rows in [('summary.csv', summary), ('per_image.csv', per_image),
                       ('per_class.csv', per_class), ('ground_truth_support.csv', support)]:
        _write_csv(run / name, rows); _copy(run / name, public / name)
    for name in ('metrics.json', 'gt_conversion.json'):
        _copy(run / name, public / name)
    write_json(public / 'selection.json', record['selection'])
    write_json(public / 'provenance.json', {k: record[k] for k in
        ('signature', 'protected_sha256', 'gt_conversion_sha256', 'sam_provenance', 'device')})
    record.update(status='complete', metrics_sha256=sha256(run / 'metrics.json')); _save(run, record)
    return metrics


def _overlay(rgb, labels, valid):
    palette = {1: (64, 224, 255), 2: (255, 190, 70), 3: (255, 80, 180),
               4: (100, 230, 90), 5: (172, 112, 240)}
    out = np.asarray(rgb).astype(np.float32).copy()
    for category, color in palette.items():
        mask = (labels == category) & valid
        out[mask] = .6 * out[mask] + .4 * np.asarray(color)
    out[~valid] = 140
    return np.rint(out).clip(0, 255).astype(np.uint8)


def render_figures(root, run, metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record)
    if record['status'] != 'complete' or metrics['signature'] != record['signature']:
        raise ValueError('Use complete metrics from this run')
    public = root / record['public_directory']; destination = public / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    title = 'Two-image implementation check' if record['smoke'] else 'Self-collected 57 · provisional polygon GT'
    labels = [LABELS[b] for b in BRANCHES]
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout='constrained')
    for row, group in enumerate(GROUPS):
        values = [metrics['results'][group][b]['mIoU'] for b in BRANCHES]
        plot_values = [np.nan if v is None else v * 100 for v in values]
        bars = axes[row, 0].bar(labels, plot_values, color=[COLORS[b] for b in BRANCHES])
        axes[row, 0].bar_label(bars, labels=['N/A' if v is None else f'{v*100:.2f}' for v in values], padding=3)
        count = sum(f['scene_type'] == group for f in record['selection']['frames'])
        axes[row, 0].set(title=f'{group} · {count} images', ylabel='Pooled mIoU (%)', ylim=(0, 100))
        axes[row, 0].tick_params(axis='x', rotation=25)
        matrix = np.array([[np.nan if (v := metrics['results'][group][b]['per_class'][n]['IoU']) is None
                            else v * 100 for n in NAMES.values()] for b in BRANCHES])
        heat = axes[row, 1].imshow(matrix, vmin=0, vmax=100, cmap='YlGnBu', aspect='auto')
        axes[row, 1].set_xticks(range(5), ['Car', 'Building', 'Traffic light', 'Sign', 'Tree'])
        axes[row, 1].set_yticks(range(7), labels)
        axes[row, 1].set_title('Per-class semantic IoU (%)')
        for i in range(7):
            for c in range(5):
                v = matrix[i, c]
                axes[row, 1].text(c, i, f'{v:.1f}' if np.isfinite(v) else 'N/A', ha='center', va='center',
                                  color='white' if v > 60 else '#172b3a')
        fig.colorbar(heat, ax=axes[row, 1], fraction=.035)
    fig.suptitle(title, fontsize=16)
    aggregate = destination / 'aggregate_metrics.png'; fig.savefig(aggregate, dpi=130); plt.close(fig)
    chosen = {}
    for frame in record['selection']['frames']:
        chosen.setdefault(frame['sequence'], frame)
    images = {(r['frame'], r['branch']): r for r in record['images']}
    targets = {r['frame']: r for r in record['targets']}
    semantic = {(r['frame'], r['branch']): r for r in metrics['semantic_files']}
    examples = []
    for sequence, frame in chosen.items():
        with Image.open(root / frame['rgb']) as im:
            original = np.asarray(im)
        with Image.open(run / targets[frame['id']]['file']) as im:
            target = np.asarray(im)
        valid = target != 255
        fig, axes = plt.subplots(2, 4, figsize=(13, 13))
        for ax in axes.ravel():
            ax.set_axis_off()
        axes.ravel()[0].imshow(_overlay(original, target, valid)); axes.ravel()[0].set_title('Semantic GT · provisional')
        for ax, branch in zip(axes.ravel()[1:], BRANCHES):
            with Image.open(run / images[(frame['id'], branch)]['file']) as im:
                rgb = np.asarray(im)
            semantic_row = semantic[(frame['id'], branch)]
            if sha256(run / semantic_row['file']) != semantic_row['sha256']:
                raise ValueError('Semantic figure source changed')
            with Image.open(run / semantic_row['file']) as im:
                prediction = np.asarray(im)
            row = next(r for r in metrics['per_image'] if r['frame'] == frame['id'] and r['branch'] == branch)
            value = 'N/A' if row['mIoU'] is None else f"{row['mIoU']*100:.2f}%"
            ax.imshow(_overlay(rgb, prediction, valid))
            ax.set_title(f"{LABELS[branch]} · {value}\n{row['classes_with_union']} classes in mean", fontsize=10)
        fig.suptitle(f"{frame['id']} · {frame['scene_type']}\n{title}", fontsize=13)
        fig.text(.5, .012, 'First filename per clip · Gray = ignore · Car cyan / Building gold / Light pink / Sign green / Tree purple',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .03, 1, .94))
        path = destination / f'{sequence}_comparison.png'; fig.savefig(path, dpi=115); plt.close(fig)
        examples.append(path.relative_to(root).as_posix())
    result = {'aggregate': aggregate.relative_to(root).as_posix(), 'examples': examples}
    write_json(public / 'figures.json', result)
    return result
