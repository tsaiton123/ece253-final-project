"""Frozen ACDC night/val evaluation; reuses the executed seven-method engine.

No training-pilot cache import, tuning or tree/vegetation remapping. Run settings
are pinned to the completed development experiment before val inference.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

from mutual.acdc_train400 import (
    BRANCHES, LABELS, COLORS, IMPLEMENTATIONS as TRAIN_IMPLEMENTATIONS,
    _environment, _runtime_key, local_run_from_pointer, _copy, _png, _save,
    prepare_images, run_inference, validate_coverage as engine_coverage,
)
from mutual.acdc_benchmark import (
    NAMES, TRAIN_IDS, _fingerprint, _write_csv, project_target, merge_instances,
    confusion_counts, scores_from_confusion, verify_sources, verify_outputs, _overlay,
)
from sam3_baseline.common import read_json, sha256, write_json
from sam3_baseline.model import check_model_files, validate_config
from yun_tong.exposure.slot import check_assets, select_device
from gary.reflection.ai import check_assets as check_ai_assets

CONFIG = 'mutual/configs/acdc_val106.json'
PUBLIC = 'mutual/results/acdc_val106'
IMPLEMENTATIONS = (*TRAIN_IMPLEMENTATIONS, 'mutual/acdc_val.py', 'sam3_baseline/categories.py')
EXPECTED_SEQUENCES = {'GOPR0351': 56, 'GOPR0356': 50}


def verify_protocol(root):
    """CPU-only lock: refuse edits to the already selected methods or parameters."""
    root = Path(root)
    settings = read_json(root / CONFIG)
    if (settings['split'] != 'val' or settings['expected_images'] != 106
            or settings['branches'] != list(BRANCHES)
            or settings['class_scope'] != list(NAMES.values())):
        raise ValueError('Require the frozen 106-image, seven-method, four-class val protocol')
    for path, digest in settings['development_frozen_sha256'].items():
        if sha256(root / path) != digest:
            raise ValueError(f'Development method/config changed; do not tune on val: {path}')
    for key in ('baseline_config', 'exposure_config', 'reflection_config', 'slot_config', 'ai_config'):
        if settings[key] not in settings['development_frozen_sha256']:
            raise ValueError('All method configs must be frozen before val')
    baseline = read_json(root / settings['baseline_config'])
    validate_config(baseline)
    return settings


def val_rows(manifest):
    if manifest['status'] != 'ready' or manifest['condition'] != 'night':
        raise ValueError('Require a ready ACDC night manifest')
    rows = sorted((r for r in manifest['images'] if r['split'] == 'val'), key=lambda r: (r['sequence'], r['id']))
    if (len(rows) != 106 or len({r['id'] for r in rows}) != 106
            or dict(Counter(r['sequence'] for r in rows)) != EXPECTED_SEQUENCES):
        raise ValueError('Require all 106 unique val frames: GOPR0351=56, GOPR0356=50')
    if {r['id'] for r in rows} & {r['id'] for r in manifest['images'] if r['split'] == 'train'}:
        raise ValueError('Training/validation frame IDs overlap')
    for row in rows:
        if (row['width'], row['height']) != (1920, 1080):
            raise ValueError('Unexpected native ACDC image size')
        for key, prefix, suffix in [('rgb', 'rgb_anon', '_rgb_anon.png'),
                                    ('labelTrainIds', 'gt', '_gt_labelTrainIds.png')]:
            path = Path(row[key])
            expected = (prefix, 'night', 'val', row['sequence'], row['id'] + suffix)
            if path.is_absolute() or path.parts != expected:
                raise ValueError('Non-validation, mismatched or unsafe source path')
    return rows


def freeze_selection(root):
    """Verify the pinned image/GT inventory without inspecting predictions or tuning."""
    root = Path(root)
    settings = verify_protocol(root)
    destination = root / settings['selection']
    frozen = read_json(destination) if destination.exists() else None
    expected = {}
    if frozen is not None:
        if (frozen.get('dataset'), frozen.get('condition'), frozen.get('split'), frozen.get('count')) != ('ACDC', 'night', 'val', 106):
            raise ValueError('Invalid frozen val manifest')
        rows = []
        for f in frozen['frames']:
            row = {k: f[k] for k in ('id', 'split', 'sequence', 'width', 'height')}
            for key in ('rgb', 'labelTrainIds'):
                if not f[key].startswith('data/external/acdc/'):
                    raise ValueError('Unexpected frozen ACDC path')
                row[key] = f[key].removeprefix('data/external/acdc/')
            rows.append(row)
        manifest = {'status': 'ready', 'condition': 'night', 'images': rows}
        expected = {f['id']: f for f in frozen['frames']}
    else:
        manifest = read_json(root / settings['source_manifest'])
    train = read_json(root / settings['train_selection'])
    train_ids = {f['id'] for f in train['frames']}
    train_hashes = {f['rgb_sha256'] for f in train['frames']}
    frames = []
    for row in val_rows(manifest):
        if row['id'] in train_ids:
            raise ValueError('Val frame also occurs in the train400 selection')
        f = {k: row[k] for k in ('id', 'split', 'sequence', 'width', 'height')}
        for key in ('rgb', 'labelTrainIds'):
            f[key] = 'data/external/acdc/' + row[key]
            path = root / f[key]
            f[key + '_sha256'] = sha256(path)
            if expected and f[key + '_sha256'] != expected[f['id']][key + '_sha256']:
                raise ValueError('Image/GT differs from frozen val selection')
            with Image.open(path) as im:
                if im.size != (1920, 1080) or im.mode != ('RGB' if key == 'rgb' else 'L'):
                    raise ValueError('Unexpected native RGB/GT format')
        if f['rgb_sha256'] in train_hashes:
            raise ValueError('Identical RGB bytes occur in train and val')
        frames.append(f)
    if frozen is not None:
        if frames != frozen['frames']:
            raise ValueError('Frozen val membership/order changed')
        return frozen
    selection = {'schema_version': 1, 'dataset': 'ACDC', 'condition': 'night', 'split': 'val',
        'count': 106, 'sampling': 'All official night/val frames; no subsampling or result-based selection.',
        'source_manifest_sha256': sha256(root / settings['source_manifest']), 'frames': frames}
    write_json(destination, selection)
    return selection


def preflight(root, model_dir, device='cuda'):
    root = Path(root)
    selection = freeze_selection(root)
    settings = verify_protocol(root)
    check_assets(root, read_json(root / settings['slot_config']))
    check_ai_assets(root, read_json(root / settings['ai_config']))
    model = check_model_files(Path(model_dir))
    if model != settings['frozen_sam_provenance']:
        raise ValueError('SAM model/processor differs from the completed development run')
    resolved = select_device(device)
    if resolved != 'cuda':
        raise ValueError("Use Gary's CUDA backend for the final comparison; CPU data checks need no model")
    result = {'images': 106, 'sequences': EXPECTED_SEQUENCES, 'branches': list(BRANCHES),
        'prompts': list(NAMES.values()), 'expected_predictions': 106 * len(BRANCHES) * len(NAMES),
        'device': resolved, 'free_disk_GB': shutil.disk_usage(root).free / 1e9,
        'model_provenance': model, 'environment': _environment(),
        'scope': 'Official night/val evaluation with frozen development settings. No test data.'}
    print(f"Verified {selection['count']} val RGB/GT pairs; {result['expected_predictions']:,} prompt predictions on {resolved}.")
    return result


def validate_coverage(record, require_complete=True):
    engine_coverage(record, require_complete)
    selection = record['selection']
    expected_count = 2 if record['smoke'] else 106
    if (selection.get('split') != 'val' or selection['count'] != expected_count
            or len(selection['frames']) != expected_count
            or len({f['id'] for f in selection['frames']}) != expected_count
            or record['expected_images'] != expected_count * len(BRANCHES)
            or record['expected_predictions'] != expected_count * len(BRANCHES) * len(NAMES)):
        raise ValueError('Incorrect val membership/coverage metadata')
    if record['config']['prompts'] != list(NAMES.values()):
        raise ValueError('Val requires the original four prompts, with no tree')
    for pair in record['pairs']:
        if pair['prompt'] != NAMES[pair['category_id']] or pair['origin'] != 'fresh':
            raise ValueError('Wrong prompt or imported training prediction')


def prepare_run(root, model_dir, device='cuda', force_new=False, smoke=True):
    """Initialize/resume metadata only; image preparation is a separate stage."""
    root = Path(root)
    pre = preflight(root, model_dir, device)
    settings = read_json(root / CONFIG)
    selection = read_json(root / settings['selection'])
    if smoke:
        # Fixed first filename from each val sequence, only after protocol freeze.
        chosen = [next(f for f in selection['frames'] if f['sequence'] == s) for s in EXPECTED_SEQUENCES]
        selection = {**selection, 'count': 2, 'frames': chosen,
            'sampling': 'Two fixed val implementation checks; no tuning or method selection permitted.'}
    paths = [CONFIG, settings['selection'], settings['train_selection'], *IMPLEMENTATIONS,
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
        'model': pre['model_provenance'], 'device': pre['device'], 'smoke': smoke, 'reuse_pilot': False})
    area = 'acdc_val106_smoke' if smoke else 'acdc_val106'
    public = root / ('outputs/mutual/acdc_val106_smoke' if smoke else PUBLIC)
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
        'separation': [], 'model': None, 'slot_model': None, 'reuse_pilot': False,
        'expected_images': selection['count'] * len(BRANCHES),
        'expected_predictions': selection['count'] * len(BRANCHES) * len(NAMES),
        'validation_images_used': True, 'test_images_used': False, 'ground_truth_modified': False,
        'sam_warmup_prompts': 0, 'timing_policy': 'Single-pass diagnostics. Cached times retain their original measurement; report fresh and reused counts separately.'}
    _save(run, record)
    write_json(pointer, {'run_directory': run.relative_to(root).as_posix(), 'signature': signature})
    return run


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
                with Image.open(path) as im:
                    prediction = np.asarray(im)
                if prediction.shape != target.shape or not np.isin(prediction, range(5)).all():
                    raise ValueError('Invalid semantic checkpoint grid/classes')
                counts = confusion_counts(prediction, target, valid)
                if counts.tolist() != scored['confusion_matrix']:
                    raise ValueError('Saved confusion counts disagree with semantic pixels')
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
    metrics = {'status': 'complete', 'scope': 'implementation_smoke_only' if record['smoke'] else 'full_night_val106',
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
            'sources_unchanged': True, 'independent_boolean_counts': True, 'validation_used': True, 'test_used': False, 'val_tuning_permitted': False}}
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
    verify_sources(root, record); verify_outputs(run, record); validate_coverage(record)
    if record['status'] != 'complete' or metrics['signature'] != record['signature']:
        raise ValueError('Use complete metrics from this val run')
    public = root / record['public_directory'] / 'figures'; public.mkdir(exist_ok=True)
    title = 'Two-image implementation check' if record['smoke'] else 'ACDC night/val: all 106 images'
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
            if i > 0:
                item = next(r for r in metrics['semantic_files'] if r['frame'] == frame['id'] and r['branch'] == BRANCHES[i-1])
                if sha256(run / item['file']) != item['sha256']:
                    raise ValueError('Semantic figure source changed')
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
        fig.text(.5,.012,'First val frame in sequence · No result-based selection · Car: cyan | Building: gold | '
                 'Traffic light: pink | Sign: green · Single-image scores are diagnostic',ha='center',fontsize=11)
        for ax in axes: ax.set_axis_off()
        fig.suptitle(f'{frame["id"]} | {title}',fontsize=15)
        fig.tight_layout(rect=(0,.04,1,.94))
        path=public/f'{sequence}_comparison.png';fig.savefig(path,dpi=120);plt.close(fig)
        examples.append(path.relative_to(root).as_posix())
    output={'aggregate':aggregate.relative_to(root).as_posix(),'examples':examples}
    write_json(root/record['public_directory']/'figures.json',output)
    return output
