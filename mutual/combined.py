"""Two fixed exposure/reflection orders, extending the completed benchmarks.

Only the two compositions trigger SAM queries. The three reference conditions
come from pinned completed runs, with matching data, GT, model and CUDA runtime.
CPU preparation is supported; it never masquerades as completed inference.
"""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import copy
import importlib.metadata
import time
import warnings

import numpy as np
from PIL import Image

from sam3_baseline.common import read_json, write_json, sha256, environment
from sam3_baseline.model import Sam3Segmenter, check_model_files, postprocess_chunks
from mutual.acdc_train400 import _runtime_key, model_matches, _png, _copy, _cleanup
from mutual.acdc_benchmark import _fingerprint, _write_csv, verify_sources, project_target
from mutual.acdc_val import freeze_selection as val_selection, verify_protocol as verify_val
from mutual.self_collected57 import inspect_dataset, five_class_config, load_segmenter, _overlay
from evaluation.semantic import merge_predictions, confusion_counts, scores_from_confusion
from yun_tong.exposure.classical import enhance_with_diagnostics, LUMA
from gary.reflection.li_brown import separate, blend

CONFIG = 'mutual/configs/combined_pipeline.json'
PUBLIC = 'mutual/results/combined'
BRANCHES = ('exposure_then_reflection', 'reflection_then_exposure')
REFERENCES = ('original', 'b_local', 'lb_half')
LABELS = {'original': 'Original', 'b_local': 'Exposure B', 'lb_half': 'Li-Brown 0.5',
          BRANCHES[0]: 'Exposure B -> Li-Brown 0.5', BRANCHES[1]: 'Li-Brown 0.5 -> Exposure B'}
SOURCES = ('mutual/combined.py', 'evaluation/semantic.py', 'mutual/self_collected57.py',
           'mutual/acdc_val.py', 'mutual/acdc_train400.py', 'mutual/acdc_benchmark.py',
           'sam3_baseline/model.py', 'sam3_baseline/common.py', 'sam3_baseline/categories.py',
           'yun_tong/exposure/classical.py', 'gary/reflection/li_brown.py')


def _environment():
    # CPU classical preprocessing does not require the learned adapters' timm.
    # Still record its absence; formal CUDA comparison retains exact matching.
    info = environment()
    for name in ('scipy', 'einops', 'timm'):
        try:
            info['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            info['packages'][name] = None
    return info


def select_components(train):
    """Rank only the completed training split, including learned competitors."""
    if train['status'] != 'complete' or train['scope'] != 'full_night_train400' or train['images'] != 400:
        raise ValueError('Component selection requires the completed train400 results')
    rows = {r['branch']: r['mIoU_percent'] for r in train['summary']}
    candidates = (('a_global', 'b_local', 'exposure_slot'), ('lb_half', 'lb_full', 'reflection_ai'))
    return tuple(max(group, key=lambda b: rows[b]) for group in candidates)


def verify_protocol(root):
    root = Path(root)
    settings = read_json(root / CONFIG)
    verify_val(root)  # Never edit the previous frozen methods/configuration.
    for path, digest in settings['frozen_sha256'].items():
        if sha256(root / path) != digest:
            raise ValueError(f'Frozen composition input changed: {path}')
    selected = select_components(read_json(root / settings['selection_metrics']))
    if selected != ('b_local', 'lb_half') or list(selected) != settings['components']:
        raise ValueError('Component selection differs from the train-only rule')
    if settings['branches'] != list(BRANCHES) or settings['intermediate_encoding'] != 'RGB_uint8_round_to_nearest':
        raise ValueError('Composition order or intermediate representation changed')
    return settings


def _safe(base, name):
    base = Path(base).resolve()
    path = (base / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(base):
        raise ValueError('Artifact path escapes its declared directory')
    return path


def dataset_info(root, dataset, smoke=True):
    """Check membership and use archived self57 GT instead of rerasterizing it."""
    root = Path(root).resolve()
    settings = verify_protocol(root)
    if dataset not in settings['datasets']:
        raise ValueError('Choose acdc_val106 or self_collected57')
    reference = read_json(root / settings['datasets'][dataset]['metrics'])
    if reference['status'] != 'complete':
        raise ValueError('An incomplete reference cannot be compared')
    archived_targets = {}
    if dataset == 'acdc_val106':
        selection = val_selection(root)
        config = read_json(root / 'configs/baseline.json')
        if config != reference['baseline']:
            raise ValueError('Reference SAM settings changed')
        frames = [{**f, 'group': 'acdc_val106'} for f in selection['frames']]
        groups = list(dict.fromkeys(f['sequence'] for f in frames))
        chosen = [next(f for f in frames if f['sequence'] == g) for g in groups]
    else:
        info = inspect_dataset(root)
        if info['selection'] != reference['selection']:
            raise ValueError('Self57 selection differs from the completed run')
        config = five_class_config(root)
        if config != reference['config']:
            raise ValueError('Five-prompt reference settings changed')
        archive = _safe(root, reference['run_directory'])
        if sha256(archive / 'summary.json') != settings['self57_summary_sha256']:
            raise ValueError('Use the unchanged archived self57 summary and target PNGs')
        saved = read_json(archive / 'summary.json')
        if saved['metrics_sha256'] != sha256(root / settings['datasets'][dataset]['metrics']):
            raise ValueError('Self57 archive and reference metrics differ')
        archived_targets = {t['frame']: {**t, 'source': str((_safe(archive, t['file'])).relative_to(root))}
                            for t in saved['targets']}
        frames = [{**f, 'group': f['scene_type']} for f in info['selection']['frames']]
        chosen = [next(f for f in frames if f['group'] == g)
                  for g in ('road_windshield', 'helicopter_demo')]
    if smoke:
        frames = chosen
    for frame in frames:
        if sha256(_safe(root, frame['rgb'])) != frame['rgb_sha256']:
            raise ValueError('RGB differs from the frozen reference')
        if archived_targets:
            target = archived_targets[frame['id']]
            if sha256(_safe(root, target['source'])) != target['sha256']:
                raise ValueError('Archived self57 target changed')
    return {'settings': settings, 'reference': reference, 'config': config,
            'frames': frames, 'archived_targets': archived_targets}


def validate_coverage(record, complete=False):
    ids = {f['id'] for f in record['frames']}
    if len(ids) != len(record['frames']) or record['branches'] != list(BRANCHES):
        raise ValueError('Duplicate frames or changed branches')
    full_count = {'acdc_val106': 106, 'self_collected57': 57}[record['dataset']]
    if len(ids) != (2 if record['smoke'] else full_count):
        raise ValueError('Scope membership does not match smoke/full dataset count')
    expected = {(f, b) for f in ids for b in BRANCHES}
    categories = range(1, len(record['config']['prompts']) + 1)
    expected_pairs = {(f, b, c) for f, b in expected for c in categories}
    images = [(r['frame'], r['branch']) for r in record['images']]
    pairs = [(p['frame'], p['branch'], p['category_id']) for p in record['pairs']]
    targets = [t['frame'] for t in record['targets']]
    if len(targets) != len(ids) or set(targets) != ids:
        raise ValueError('Require one frozen target per frame')
    if len(set(images)) != len(images) or not set(images) <= expected:
        raise ValueError('Duplicate/unexpected input')
    if len(set(pairs)) != len(pairs) or not set(pairs) <= expected_pairs:
        raise ValueError('Duplicate/unexpected prediction')
    if not {p[:2] for p in pairs} <= set(images):
        raise ValueError('Prediction lacks its input')
    for pair in record['pairs']:
        if pair['prompt'] != record['config']['prompts'][pair['category_id'] - 1]:
            raise ValueError('Wrong prompt/category')
    if (record['expected_images'], record['expected_predictions']) != (len(expected), len(expected_pairs)):
        raise ValueError('Incorrect expected coverage')
    if complete and (set(images) != expected or set(pairs) != expected_pairs):
        raise ValueError('Incomplete coverage; no full-dataset score can be exported')


def verify_outputs(run, record):
    validate_coverage(record)
    for row in [*record['targets'], *record['images'], *record['intermediates']]:
        if sha256(_safe(run, row['file'])) != row['sha256']:
            raise ValueError('Saved GT/input/intermediate changed')
    images = {(r['frame'], r['branch']): r for r in record['images']}
    for pair in record['pairs']:
        if (sha256(_safe(run, pair['mask_file'])) != pair['mask_sha256'] or
                pair['input_sha256'] != images[(pair['frame'], pair['branch'])]['sha256']):
            raise ValueError('Prediction/input provenance changed')


def prepare_run(root, dataset, smoke=True, force_new=False):
    """CPU-only initialization. No checkpoint or GPU is loaded here."""
    root = Path(root).resolve()
    info = dataset_info(root, dataset, smoke)
    settings, frames = info['settings'], info['frames']
    protected = {p: sha256(root / p) for p in (CONFIG, *SOURCES, *settings['frozen_sha256'])}
    for f in frames:
        protected[f['rgb']] = f['rgb_sha256']
        if dataset == 'acdc_val106':
            protected[f['labelTrainIds']] = f['labelTrainIds_sha256']
        else:
            t = info['archived_targets'][f['id']]
            protected[t['source']] = t['sha256']
    env = _environment()
    signature = _fingerprint({'protected': protected, 'frames': frames, 'config': info['config'],
                              'runtime': _runtime_key(env), 'smoke': smoke, 'dataset': dataset})
    area = root / 'outputs/mutual/combined' / ('smoke' if smoke else 'full') / dataset
    pointer = area / 'latest_run.json'
    if pointer.exists() and not force_new:
        run = _safe(root, read_json(pointer)['run_directory'])
        record = read_json(run / 'summary.json')
        if record['signature'] != signature:
            raise ValueError('Code/data/runtime changed: preserve old run and use force_new=True')
        verify_sources(root, record); verify_outputs(run, record)
        return run
    run = area / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    for folder in ('inputs', 'intermediates', 'targets', 'masks', 'semantic', 'figures'):
        (run / folder).mkdir(parents=True, exist_ok=True)
    targets = []
    for f in frames:
        path = run / 'targets' / f'{f["id"]}.png'
        if dataset == 'acdc_val106':
            with Image.open(root / f['labelTrainIds']) as im:
                target, valid = project_target(np.array(im))
            target[~valid] = 255
            _png(path, target)
        else:
            _copy(root / info['archived_targets'][f['id']]['source'], path)
        targets.append({'frame': f['id'], 'file': str(path.relative_to(run)), 'sha256': sha256(path)})
    record = {'status': 'initialized', 'dataset': dataset, 'smoke': smoke, 'signature': signature,
              'frames': frames, 'config': info['config'], 'settings': settings, 'branches': list(BRANCHES),
              'protected_sha256': protected, 'preparation_environment': env,
              'targets': targets, 'images': [], 'intermediates': [], 'pairs': [], 'model': None,
              'expected_images': len(frames) * 2,
              'expected_predictions': len(frames) * 2 * len(info['config']['prompts']),
              'reference_metrics': settings['datasets'][dataset]['metrics'],
              'public_directory': str((run if smoke else root / PUBLIC / dataset).relative_to(root)),
              'selection_policy': settings['selection_policy'],
              'analysis_status': 'post_hoc_extension_after_single_method_val_review'}
    write_json(run / 'summary.json', record)
    write_json(pointer, {'run_directory': str(run.relative_to(root)), 'signature': signature})
    return run


def _uint8(rgb):
    if rgb.dtype != np.float32 or not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 1)):
        raise ValueError('Expected bounded RGB float32')
    return np.rint(rgb * 255).clip(0, 255).astype(np.uint8)


def compose(rgb, exposure, reflection, diagnostics=None):
    """R(E(I)) and E(R(I)); re-estimate each second stage on its actual input.

    uint8 round-trip at the stage boundary matches the standalone PNG interface.
    No original-image reflection estimate is reused for the exposure-first order.
    """
    immutable = rgb.copy()
    diagnostics = {} if diagnostics is None else diagnostics
    diagnostics['exposure_luma_reference_max_abs_error'] = []
    def E(x):
        # Match the earlier benchmark's independent check for macOS BLAS warning
        # flags: finite output alone must not hide an incorrect luma product.
        double = x.astype(np.float64)
        matrix_luma = double @ LUMA
        scalar_luma = sum(double[..., c] * LUMA[c] for c in range(3))
        error = float(np.abs(matrix_luma - scalar_luma).max())
        if not np.isfinite(matrix_luma).all() or error > 5e-16:
            raise ValueError('Exposure luma differs from the scalar reference')
        diagnostics['exposure_luma_reference_max_abs_error'].append(error)
        return enhance_with_diagnostics(x, exposure)[0]
    def R(x):
        transmission, _, _ = separate(x, reflection)
        return blend(x, transmission, .5)
    intermediate, outputs, elapsed = {}, {}, {}
    for first, second, branch in ((E, R, BRANCHES[0]), (R, E, BRANCHES[1])):
        tick = time.perf_counter()
        stage1 = _uint8(first(rgb))
        stage2 = _uint8(second(stage1.astype(np.float32) / np.float32(255)))
        if stage1.shape != rgb.shape or stage2.shape != rgb.shape:
            raise ValueError('Preprocessing changed the native grid')
        intermediate[branch], outputs[branch] = stage1, stage2
        elapsed[branch] = time.perf_counter() - tick
    np.testing.assert_array_equal(rgb, immutable)
    return intermediate, outputs, elapsed


def prepare_images(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record)
    exposure = next(b['config'] for b in read_json(root / 'yun_tong/configs/classical_pilot.json')['branches']
                    if b['id'] == 'b_local')
    reflection = read_json(root / 'gary/configs/li_brown_pilot.json')['li_brown']
    done = {(r['frame'], r['branch']) for r in record['images']}
    try:
        for i, frame in enumerate(record['frames'], 1):
            if all((frame['id'], b) in done for b in BRANCHES):
                continue
            with Image.open(root / frame['rgb']) as im:
                rgb = np.asarray(im, dtype=np.float32) / np.float32(255)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', RuntimeWarning)
                diagnostics = {}
                intermediate, outputs, times = compose(rgb, exposure, reflection, diagnostics)
            for branch in BRANCHES:
                if (frame['id'], branch) in done:
                    continue
                for folder, pixels, key in (('intermediates', intermediate[branch], 'intermediates'),
                                            ('inputs', outputs[branch], 'images')):
                    path = run / folder / f'{frame["id"]}__{branch}.png'
                    _png(path, pixels)
                    record[key].append({'frame': frame['id'], 'branch': branch,
                        'file': str(path.relative_to(run)), 'sha256': sha256(path),
                        'preprocessing_seconds': times[branch],
                        'diagnostics': diagnostics,
                        'warnings': sorted({str(w.message) for w in caught})})
                done.add((frame['id'], branch))
                record['status'] = 'preparing'
                write_json(run / 'summary.json', record)
            print(f'{record["dataset"]}: prepared {i}/{len(record["frames"])} frames', flush=True)
        record['status'] = 'images_ready' if len(record['pairs']) < record['expected_predictions'] else record['status']
        write_json(run / 'summary.json', record)
        return record
    except BaseException:
        record['status'] = 'preparation_interrupted'; write_json(run / 'summary.json', record)
        raise


def check_inference_environment(root, record, model_dir):
    import torch
    reference = read_json(Path(root) / record['reference_metrics'])
    live = _environment()
    if not torch.cuda.is_available():
        raise ValueError('Formal inference requires the reference CUDA host; CPU preparation is complete separately')
    if (_runtime_key(live) != _runtime_key(reference['environment']) or
            _runtime_key(record['preparation_environment']) != _runtime_key(live)):
        raise ValueError('Prepare and infer in the same frozen reference environment; no cross-host cache import')
    if torch.cuda.get_device_name() != reference['model']['device_name']:
        raise ValueError('GPU differs from reference; do not silently combine its scores')
    if check_model_files(Path(model_dir)) != reference['model']['model_provenance']:
        raise ValueError('SAM/processor checkpoint differs from reference')
    return reference, live


def run_inference(root, run, model_dir):
    import torch
    from transformers.utils import logging as hf_logging
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record)
    if len(record['images']) != record['expected_images']:
        raise ValueError('Prepare all inputs first')
    if len(record['pairs']) == record['expected_predictions']:
        validate_coverage(record, True)
        print('All saved predictions verified; zero new SAM calls.')
        return record
    reference, env = check_inference_environment(root, record, model_dir)
    torch.set_num_threads(4); hf_logging.set_verbosity_error()
    model = None
    try:
        loader = load_segmenter if record['dataset'] == 'self_collected57' else Sam3Segmenter
        model = loader(Path(model_dir), record['config'], 'cuda')
        if (not model_matches(model.details, reference['model']) or
                (record['model'] and not model_matches(model.details, record['model']))):
            raise ValueError('Loaded SAM metadata differ from reference/cached predictions')
        record.update(model=model.details, inference_environment=env, status='running')
        write_json(run / 'summary.json', record)
        done = {(p['frame'], p['branch'], p['category_id']) for p in record['pairs']}
        for row in record['images']:
            with Image.open(run / row['file']) as im:
                image = im.convert('RGB')
            for category, prompt in enumerate(record['config']['prompts'], 1):
                key = row['frame'], row['branch'], category
                if key in done:
                    continue
                model.synchronize(); tick = time.perf_counter()
                inputs = model.processor(images=image, text=prompt, return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    outputs = model.model(**inputs)
                    chunks = list(postprocess_chunks(model.processor, outputs, image.height, image.width, record['config']))
                masks, boxes, scores = (np.concatenate([c[i] for c in chunks]) for i in range(3))
                model.synchronize(); elapsed = time.perf_counter() - tick
                path = run / 'masks' / f'{row["frame"]}__{row["branch"]}__{category}.npz'
                tmp = path.with_suffix('.npz.tmp')
                with tmp.open('wb') as stream:
                    np.savez_compressed(stream, masks=masks, boxes_xyxy=boxes.astype(np.float32),
                                        scores=scores.astype(np.float32),
                                        category_ids=np.full(len(scores), category, np.int32))
                tmp.replace(path)
                record['pairs'].append({'frame': row['frame'], 'branch': row['branch'],
                    'category_id': category, 'prompt': prompt, 'input_sha256': row['sha256'],
                    'mask_file': str(path.relative_to(run)), 'mask_sha256': sha256(path),
                    'candidate_count': len(scores), 'seconds': elapsed, 'origin': 'fresh'})
                done.add(key); write_json(run / 'summary.json', record)
                message = f'{len(done)}/{record["expected_predictions"]} {key} {elapsed:.2f}s'
                with (run / 'progress.log').open('a') as log:
                    log.write(message + '\n')
                print(message, flush=True)
                del inputs, outputs, chunks, masks, boxes, scores
                _cleanup('cuda')
        validate_coverage(record, True)
        record['status'] = 'inference_complete'; write_json(run / 'summary.json', record)
        return record
    except BaseException:
        record['status'] = 'inference_interrupted'; write_json(run / 'summary.json', record)
        raise
    finally:
        del model
        _cleanup('cuda')


def _reference_groups(reference, dataset):
    return ({'acdc_val106': reference['results']} if dataset == 'acdc_val106' else
            {g: reference['results'][g] for g in ('road_windshield', 'helicopter_demo')})


def evaluate_run(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record, True)
    reference = read_json(root / record['reference_metrics'])
    if not model_matches(record['model'], reference['model']):
        raise ValueError('Cannot compare predictions from a different model/backend')
    names = dict(enumerate(record['config']['prompts'], 1))
    size = len(names) + 1
    targets = {t['frame']: t for t in record['targets']}
    pairs = {(p['frame'], p['branch'], p['category_id']): p for p in record['pairs']}
    totals = defaultdict(lambda: np.zeros((size, size), np.int64))
    sequences = defaultdict(lambda: np.zeros((size, size), np.int64))
    per_image, support, semantic_files = [], [], []
    for frame in record['frames']:
        with Image.open(run / targets[frame['id']]['file']) as im:
            labels = np.array(im)
        if labels.shape != (frame['height'], frame['width']) or not np.isin(labels, [*range(size), 255]).all():
            raise ValueError('Invalid target grid/classes')
        valid = labels != 255
        target = np.where(valid, labels, 0).astype(np.uint8)
        support.append({'frame': frame['id'], 'group': frame['group'], 'valid_pixels': int(valid.sum()),
                        'ignored_pixels': int((~valid).sum()),
                        **{n: int((target[valid] == c).sum()) for c, n in names.items()}})
        for branch in BRANCHES:
            prediction = np.zeros(target.shape, np.uint8)
            best = np.full(target.shape, -np.inf, np.float32)
            for c in names:
                pair = pairs[(frame['id'], branch, c)]
                with np.load(run / pair['mask_file'], allow_pickle=False) as data:
                    if (data['scores'].ndim != 1 or data['category_ids'].shape != data['scores'].shape or
                            not np.all(data['category_ids'] == c) or len(data['scores']) != pair['candidate_count']):
                        raise ValueError('Invalid prediction category/count metadata')
                    merge_predictions(prediction, best, data['masks'], data['scores'], c,
                                      record['config']['display_threshold'])
            counts = confusion_counts(prediction, target, valid, len(names))
            totals[(frame['group'], branch)] += counts
            sequences[(frame['sequence'], branch)] += counts
            score = scores_from_confusion(counts, names)
            per_image.append({'frame': frame['id'], 'group': frame['group'], 'sequence': frame['sequence'],
                              'branch': branch, 'mIoU': score['mIoU'],
                              'classes_with_union': score['classes_with_union'],
                              **{n + '_IoU': r['IoU'] for n, r in score['per_class'].items()}})
            path = run / 'semantic' / f'{frame["id"]}__{branch}.png'
            _png(path, prediction)
            write_json(path.with_suffix('.json'), score)
            semantic_files.append({'frame': frame['id'], 'branch': branch,
                                   'file': str(path.relative_to(run)), 'sha256': sha256(path)})
    results, summary = {}, []
    for group in dict.fromkeys(f['group'] for f in record['frames']):
        results[group] = {b: scores_from_confusion(totals[(group, b)], names) for b in BRANCHES}
        if not record['smoke']:
            prior = _reference_groups(reference, record['dataset'])[group]
            for b in BRANCHES:
                np.testing.assert_array_equal(totals[(group, b)].sum(axis=1),
                                              np.asarray(prior['original']['confusion_matrix']).sum(axis=1))
            results[group] = {**{b: copy.deepcopy(prior[b]) for b in REFERENCES}, **results[group]}
        for b, score in results[group].items():
            original = results[group].get('original')
            summary.append({'group': group, 'branch': b,
                'images': sum(f['group'] == group for f in record['frames']),
                'mIoU_percent': score['mIoU'] * 100 if score['mIoU'] is not None else None,
                'delta_vs_original_pp': (score['mIoU'] - original['mIoU']) * 100
                    if original and score['mIoU'] is not None and original['mIoU'] is not None else None,
                'classes_with_union': score['classes_with_union'],
                'origin': 'frozen_reference_metrics' if b in REFERENCES else 'new_composition',
                **{n + '_IoU_percent': r['IoU'] * 100 if r['IoU'] is not None else None
                   for n, r in score['per_class'].items()}})
    # Paired single-image diagnostics for the fixed combined-artifact example.
    # These are never averaged to obtain the pooled scores above.
    matched_per_image = list(per_image)
    frame_info = {f['id']: f for f in record['frames']}
    for row in reference.get('per_image', []):
        if row['frame'] in frame_info and row['branch'] in REFERENCES:
            f = frame_info[row['frame']]
            matched_per_image.append({'frame': f['id'], 'group': f['group'], 'sequence': f['sequence'],
                'branch': row['branch'], 'mIoU': row['mIoU'], 'classes_with_union': row['classes_with_union'],
                **{n + '_IoU': row[n + '_IoU'] for n in names.values()}})
    paired_keys = [(r['frame'], r['branch']) for r in matched_per_image]
    if (len(paired_keys) != len(set(paired_keys)) or set(paired_keys) !=
            {(f, b) for f in frame_info for b in (*REFERENCES, *BRANCHES)}):
        raise ValueError('Missing/duplicate paired reference image scores')
    metrics = {'status': 'complete', 'scope': 'smoke_only' if record['smoke'] else record['dataset'],
        'analysis_status': record['analysis_status'], 'selection_policy': record['selection_policy'],
        'run_directory': str(run.relative_to(root)), 'signature': record['signature'],
        'results': results, 'summary': summary, 'per_image': per_image,
        'matched_per_image': matched_per_image, 'ground_truth_support': support,
        'per_sequence': {s: {b: scores_from_confusion(sequences[(s, b)], names) for b in BRANCHES}
                         for s in dict.fromkeys(f['sequence'] for f in record['frames'])},
        'semantic_files': semantic_files, 'reference_metrics': record['reference_metrics'],
        'reference_metrics_sha256': sha256(root / record['reference_metrics']),
        'model': record['model'], 'environment': record['inference_environment'],
        'coverage': {'images': len(record['frames']), 'new_inputs': len(record['images']),
                     'fresh_predictions': len(record['pairs']), 'imported_prediction_files': 0},
        'limitations': record['settings']['limitations']}
    write_json(run / 'metrics.json', metrics)
    public = root / record['public_directory']; public.mkdir(parents=True, exist_ok=True)
    write_json(public / 'metrics.json', metrics)
    for name, rows in [('summary', summary), ('per_image', per_image),
                       ('matched_per_image', matched_per_image), ('ground_truth_support', support)]:
        _write_csv(public / f'{name}.csv', rows)
    record.update(status='complete', metrics_sha256=sha256(run / 'metrics.json'))
    write_json(run / 'summary.json', record)
    return metrics


def render_previews(root, run):
    """RGB-only previews; never label these as segmentation/inference results."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    verify_sources(root, record); verify_outputs(run, record)
    rows = {(r['frame'], r['branch']): r for r in record['images']}
    stages = {(r['frame'], r['branch']): r for r in record['intermediates']}
    chosen = {}
    for f in record['frames']:
        chosen.setdefault(f['sequence'], f)
    paths = []
    for f in chosen.values():
        if not all((f['id'], b) in rows for b in BRANCHES):
            continue
        sources = [root / f['rgb'], run / stages[(f['id'], BRANCHES[0])]['file'],
                   run / stages[(f['id'], BRANCHES[1])]['file'],
                   *(run / rows[(f['id'], b)]['file'] for b in BRANCHES)]
        fig, axes = plt.subplots(1, 5, figsize=(15, 5 if f['height'] > f['width'] else 3.1))
        for ax, label, path in zip(axes, (*REFERENCES, *BRANCHES), sources):
            with Image.open(path) as im:
                ax.imshow(np.array(im))
            ax.set_title(LABELS[label].replace(' -> ', '\nthen '), fontsize=9); ax.axis('off')
        fig.suptitle(f'{f["id"]} | preprocessing only; SAM not shown', fontsize=11)
        fig.tight_layout()
        path = run / 'figures' / f'{f["id"]}_inputs.png'
        fig.savefig(path, dpi=120); plt.close(fig); paths.append(str(path.relative_to(root)))
    return paths


def render_results(root, run):
    """Pooled results and GT + two composed predictions, on fixed first frames."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json'); verify_outputs(run, record)
    if record['status'] != 'complete' or sha256(run / 'metrics.json') != record['metrics_sha256']:
        raise ValueError('Require verified complete scores')
    metrics = read_json(run / 'metrics.json')
    public = root / record['public_directory'] / 'figures'; public.mkdir(parents=True, exist_ok=True)
    figures = []
    for group in metrics['results']:
        data = [r for r in metrics['summary'] if r['group'] == group]
        fig, ax = plt.subplots(figsize=(8, 3.7))
        values = [r['mIoU_percent'] for r in data]
        ax.barh([LABELS[r['branch']] for r in data], values, color='#168879')
        ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel('Pooled semantic mIoU (%)')
        ax.set_title(group + (' | smoke only' if record['smoke'] else ' | fixed comparison'))
        for i, value in enumerate(values):
            if value is not None:
                ax.text(value + 1, i, f'{value:.2f}', va='center')
        fig.tight_layout(); path = public / f'{group}_miou.png'
        fig.savefig(path, dpi=150); plt.close(fig); figures.append(str(path.relative_to(root)))
    targets = {r['frame']: r for r in record['targets']}
    images = {(r['frame'], r['branch']): r for r in record['images']}
    semantics = {(r['frame'], r['branch']): r for r in metrics['semantic_files']}
    chosen = {}
    for f in record['frames']:
        chosen.setdefault(f['sequence'], f)
    for f in chosen.values():
        with Image.open(root / f['rgb']) as im: rgb = np.array(im)
        with Image.open(run / targets[f['id']]['file']) as im: gt = np.array(im)
        panels = [('GT', _overlay(rgb, gt, gt != 255))]
        for b in BRANCHES:
            with Image.open(run / images[(f['id'], b)]['file']) as im: image = np.array(im)
            sem = semantics[(f['id'], b)]
            if sha256(run / sem['file']) != sem['sha256']:
                raise ValueError('Semantic plot source changed')
            with Image.open(run / sem['file']) as im: labels = np.array(im)
            panels.append((LABELS[b], _overlay(image, labels, gt != 255)))
        fig, axes = plt.subplots(1, 3, figsize=(12, 6 if f['height'] > f['width'] else 3.5))
        for ax, (label, pixels) in zip(axes, panels):
            ax.imshow(pixels); ax.axis('off'); ax.set_title(label, fontsize=10)
        fig.suptitle(f'{f["id"]} | fixed first frame per sequence', fontsize=12)
        fig.text(.5, .01, 'Car: cyan | Building: gold | Light: pink | Sign: green | Tree: purple | Ignore: gray',
                 ha='center', fontsize=9)
        fig.tight_layout(rect=(0,.03,1,.96)); path = public / f'{f["id"]}_semantic.png'
        fig.savefig(path, dpi=150); plt.close(fig); figures.append(str(path.relative_to(root)))
    write_json(public.parent / 'figures.json', figures)
    return figures
