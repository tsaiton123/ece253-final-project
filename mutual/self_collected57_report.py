"""CPU-only audit and plot refresh of Gary's immutable self57 run.

Does not load models, change annotations, overwrite raw run files, or rewrite
inference source hashes. Derived receipts/figures live outside the archived run.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
from PIL import Image

from sam3_baseline.common import read_json, write_json, sha256
from evaluation.semantic import scores_from_confusion
from mutual.self_collected57 import (
    BRANCHES, NAMES, GROUPS, LABELS, _overlay, inspect_dataset, convert_targets,
    validate_coverage, verify_outputs,
)

PUBLIC = 'mutual/results/self_collected57'


def audit_run(root, run):
    root, run = Path(root).resolve(), Path(run).resolve()
    public = root / PUBLIC
    record = read_json(run / 'summary.json')
    metrics = read_json(run / 'metrics.json')
    validate_coverage(record); verify_outputs(run, record)
    if record['status'] != 'complete' or record['smoke'] or metrics['images'] != 57:
        raise ValueError('Require the completed 57-image run')
    if (sha256(run / 'metrics.json') != record['metrics_sha256']
            or sha256(run / 'metrics.json') != sha256(public / 'metrics.json')
            or metrics['signature'] != record['signature']):
        raise ValueError('Published and archived metrics differ')
    checked, unavailable = [], []
    for path, digest in record['protected_sha256'].items():
        source = root / path
        if not source.is_file():
            unavailable.append(path)
        elif sha256(source) != digest:
            raise ValueError(f'Available source/input changed: {path}')
        else:
            checked.append(path)
    # No need to install missing GPU checkpoints to audit existing pixel outputs.
    if any(not p.startswith(('models/', 'data/external/xreflection/')) for p in unavailable):
        raise ValueError('Missing required non-model source or dataset file')
    dataset = inspect_dataset(root)
    if dataset['selection'] != record['selection']:
        raise ValueError('Raw run selection differs from the frozen dataset')
    derived = root / 'outputs/handoffs/self57_audit'
    gt = convert_targets(root, derived, dataset['selection'], dataset['settings'])
    targets = {r['frame']: r for r in record['targets']}
    gt_differences = []
    png_byte_differences = 0
    for item in gt['rows']:
        if item['sha256'] != targets[item['frame']]['sha256']:
            png_byte_differences += 1
        with Image.open(run / targets[item['frame']]['file']) as im: archived = np.asarray(im)
        with Image.open(derived / item['file']) as im: rebuilt = np.asarray(im)
        different = np.argwhere(archived != rebuilt)
        if len(different):
            gt_differences.append({'frame': item['frame'], 'pixels': len(different),
                'coordinates_yx_and_labels': [[int(y), int(x), int(archived[y, x]), int(rebuilt[y, x])]
                                              for y, x in different]})
    pairs = {(p['frame'], p['branch'], p['category_id']): p for p in record['pairs']}
    semantics = {(p['frame'], p['branch']): p for p in metrics['semantic_files']}
    totals = defaultdict(lambda: np.zeros((6, 6), np.int64))
    clips = defaultdict(lambda: np.zeros((6, 6), np.int64))
    for index, frame in enumerate(record['selection']['frames'], 1):
        with Image.open(run / targets[frame['id']]['file']) as im:
            target = np.asarray(im)
        valid = target != 255
        for branch in BRANCHES:
            prediction = np.zeros(target.shape, np.uint8)
            best = np.full(target.shape, -np.inf, np.float32)
            for category in NAMES:
                p = pairs[(frame['id'], branch, category)]
                with np.load(run / p['mask_file'], allow_pickle=False) as data:
                    masks, scores = data['masks'], data['scores']
                    if (masks.dtype != bool or masks.shape != (len(scores), *target.shape)
                            or scores.shape != (p['candidate_count'],)
                            or data['category_ids'].shape != scores.shape
                            or not np.all(data['category_ids'] == category)
                            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
                        raise ValueError('Invalid archived native mask/category/score')
                    # Independently rebuild the final class map from raw instances.
                    for mask, score in zip(masks, scores):
                        if score >= record['config']['display_threshold']:
                            take = mask & (score >= best)
                            prediction[take] = category
                            best[take] = score
            semantic = semantics[(frame['id'], branch)]
            if sha256(run / semantic['file']) != semantic['sha256']:
                raise ValueError('Archived semantic hash changed')
            with Image.open(run / semantic['file']) as im:
                np.testing.assert_array_equal(prediction, np.asarray(im))
            encoded = target[valid].astype(np.int64) * 6 + prediction[valid]
            counts = np.bincount(encoded, minlength=36).reshape(6, 6)
            saved = read_json((run / semantic['file']).with_suffix('.json'))
            np.testing.assert_array_equal(counts, saved['confusion_matrix'])
            for category in NAMES:
                assert counts[category, category] == np.count_nonzero(valid & (target == category) & (prediction == category))
            score = scores_from_confusion(counts, NAMES)
            image_row = next(r for r in metrics['per_image'] if r['frame'] == frame['id'] and r['branch'] == branch)
            assert score['mIoU'] == image_row['mIoU']
            for group in (frame['scene_type'], 'all57_supplementary'):
                totals[(group, branch)] += counts
            clips[(frame['sequence'], branch)] += counts
        print(f'Raw-mask audit: {index}/57 frames', flush=True)
    for group in (*GROUPS, 'all57_supplementary'):
        for branch in BRANCHES:
            assert scores_from_confusion(totals[(group, branch)], NAMES) == metrics['results'][group][branch]
    for clip in metrics['per_clip']:
        for branch in BRANCHES:
            assert scores_from_confusion(clips[(clip, branch)], NAMES) == metrics['per_clip'][clip][branch]
    archived_gt_audit = read_json(run / 'gt_conversion.json')
    report = {'status': 'archived_outputs_verified', 'verified_local_date': '2026-12-03',
        'run_directory': run.relative_to(root).as_posix(), 'run_signature': record['signature'],
        'summary_sha256': sha256(run / 'summary.json'), 'metrics_sha256': sha256(run / 'metrics.json'),
        'auditor_sha256': sha256(Path(__file__)), 'original_release_verified': True,
        'available_protected_files_verified': len(checked), 'unavailable_model_assets': unavailable,
        'missing_assets_scope': 'Not needed for CPU mask audit; local GPU/model reproducibility was not re-executed.',
        'rebuilt_GT_pixel_maps_matching': 57 - len(gt_differences),
        'rebuilt_GT_PNG_byte_differences': png_byte_differences,
        'GT_regeneration_pixel_differences': gt_differences,
        'GT_regeneration_note': 'Same annotation/source hashes and Pillow 11.3.0; macOS rebuild differs at three boundary pixels in two frames. Cause not established. Archived GT remains the scoring reference for every method; no GT silently replaced.',
        'raw_prediction_files_verified': len(pairs),
        'semantic_maps_rebuilt_exactly': len(semantics), 'per_image_and_pooled_scores_match': True,
        'model_calls': 0, 'annotations_modified': False, 'independent_human_GT_approval': False,
        'GT_overlap': {k: sum(r[k] for r in archived_gt_audit['rows']) for k in (
            'raw_cross_class_overlap_pixels', 'resolved_foreground_over_background_pixels',
            'ignored_foreground_conflict_pixels', 'ignored_background_conflict_pixels', 'ignored_pixels')}}
    write_json(public / 'raw_mask_audit.json', report)
    return report


def render_comparisons(root, run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root, run = Path(root).resolve(), Path(run).resolve()
    public = root / PUBLIC
    audit = read_json(public / 'raw_mask_audit.json')
    if (audit['status'] != 'archived_outputs_verified' or sha256(run / 'summary.json') != audit['summary_sha256']
            or sha256(run / 'metrics.json') != audit['metrics_sha256']):
        raise ValueError('Audit the unchanged archived run before plotting')
    record = read_json(run / 'summary.json'); metrics = read_json(run / 'metrics.json')
    targets = {r['frame']: r for r in record['targets']}
    inputs = {(r['frame'], r['branch']): r for r in record['images']}
    semantic = {(r['frame'], r['branch']): r for r in metrics['semantic_files']}
    chosen = {}
    for frame in record['selection']['frames']:
        chosen.setdefault(frame['sequence'], frame)
    examples = []
    for clip, frame in chosen.items():
        target_item = targets[frame['id']]
        if sha256(run / target_item['file']) != target_item['sha256'] or sha256(root / frame['rgb']) != frame['rgb_sha256']:
            raise ValueError('GT/original figure input changed')
        with Image.open(run / target_item['file']) as im: target = np.asarray(im)
        valid = target != 255
        with Image.open(root / frame['rgb']) as im: original = np.asarray(im)
        panels = [('Semantic GT\nProvisional polygon coverage', _overlay(original, target, valid))]
        for branch in BRANCHES:
            rgb_item = inputs[(frame['id'], branch)]; mask_item = semantic[(frame['id'], branch)]
            for item in (rgb_item, mask_item):
                if sha256(run / item['file']) != item['sha256']:
                    raise ValueError('Saved figure input changed')
            with Image.open(run / rgb_item['file']) as im: rgb = np.asarray(im)
            with Image.open(run / mask_item['file']) as im: mask = np.asarray(im)
            row = next(r for r in metrics['per_image'] if r['frame'] == frame['id'] and r['branch'] == branch)
            value = 'N/A' if row['mIoU'] is None else f"{row['mIoU'] * 100:.2f}%"
            title = f"{LABELS[branch]} | image mIoU {value}\n{row['classes_with_union']} classes in mean"
            panels.append((title, _overlay(rgb, mask, valid)))
        # Dedicated white title rows prevent any text from entering portrait images.
        fig = plt.figure(figsize=(14, 15), facecolor='white')
        grid = fig.add_gridspec(4, 4, height_ratios=(.55, 5.8, .55, 5.8),
                               left=.025, right=.975, bottom=.045, top=.925, hspace=.08, wspace=.04)
        for i, (title, pixels) in enumerate(panels):
            row, col = divmod(i, 4)
            text_ax = fig.add_subplot(grid[row * 2, col]); text_ax.set_axis_off()
            text_ax.text(.5, .5, title, ha='center', va='center', fontsize=10, color='#172b3a')
            image_ax = fig.add_subplot(grid[row * 2 + 1, col]); image_ax.set_axis_off()
            image_ax.imshow(pixels, aspect='equal')
        fig.suptitle(f"{frame['id']} | {frame['scene_type']}\nSelf-collected 57: fixed first frame per clip", y=.975, fontsize=15)
        fig.text(.5, .020, 'Car: cyan | Building: gold | Light: pink | Sign: green | Tree: purple | Ignore: gray\n'
                 'Single-image scores are diagnostic; report pooled road and helicopter scores separately.',
                 ha='center', va='center', fontsize=10)
        path = public / 'figures' / f'{clip}_comparison.png'
        fig.savefig(path, dpi=120); plt.close(fig)
        examples.append(path.relative_to(root).as_posix())
    figures = read_json(public / 'figures.json')
    figures['examples'] = examples
    write_json(public / 'figures.json', figures)
    write_json(public / 'figure_refresh.json', {'status': 'rendered_from_verified_saved_outputs',
        'renderer': 'mutual/self_collected57_report.py', 'renderer_sha256': sha256(Path(__file__)),
        'raw_mask_audit_sha256': sha256(public / 'raw_mask_audit.json'),
        'raw_run_modified': False, 'metrics_modified': False, 'new_model_calls': 0,
        'layout': 'Separate white title rows above both portrait image rows.',
        'figures_sha256': {p: sha256(root / p) for p in examples}})
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--render-only', action='store_true', help='Requires a matching successful audit receipt.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run = args.run if args.run.is_absolute() else root / args.run
    if not args.render_only: audit_run(root, run)
    print(render_comparisons(root, run))


if __name__ == '__main__':
    main()
