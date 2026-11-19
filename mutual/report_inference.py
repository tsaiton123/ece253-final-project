"""Real SAM 3 comparisons for the two selected midterm-report frames."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import gc
import json
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sam3_baseline.common import environment, read_json, sha256, write_json
from sam3_baseline.model import Sam3Segmenter, postprocess_chunks, validate_config
from sam3_baseline.results import COLORS, save_predictions
from evaluation.mask_ap import polygons_to_mask
from yun_tong.exposure.classical import enhance_with_diagnostics
from gary.reflection.li_brown import blend, separate

BRANCHES = ['original', 'a_global', 'b_local', 'lb_half', 'lb_full']
TRAIN_IDS = {1: 13, 2: 2, 3: 6, 4: 7}
LABEL_IDS = {1: 26, 2: 11, 3: 19, 4: 20}
CLASS_NAMES = {1: 'Car', 2: 'Building', 3: 'Traffic light', 4: 'Sign'}
INK, BG = '#172B3A', '#F8F9FB'


def selected_frames(root):
    return [
        {'id': 'self_collected', 'title': 'Self-collected: img6078_27s',
         'stem': 'img6078_27s__000000', 'split': 'development',
         'rgb': 'data/pilots/road_pilot_001/images/img6078_27s__000000.png',
         'width': 720, 'height': 1280, 'gt_kind': 'human_polygons'},
        {'id': 'acdc', 'title': 'ACDC night/train: GOPR0351_frame_000233',
         'stem': 'GOPR0351_frame_000233', 'split': 'train',
         'rgb': 'data/external/acdc/rgb_anon/night/train/GOPR0351/GOPR0351_frame_000233_rgb_anon.png',
         'width': 1920, 'height': 1080, 'gt_kind': 'semantic_labels'},
    ]


def ground_truth(root, frame):
    """Return class-colored masks without treating semantic regions as instances."""
    if frame['gt_kind'] == 'human_polygons':
        ann_path = root / 'data/annotations/road_pilot_001/annotations.coco.json'
        notes_path = root / 'data/annotations/road_pilot_001/annotation_notes.json'
        ann, notes = read_json(ann_path), read_json(notes_path)
        source_image = next(i for i in ann['images'] if i['file_name'] == frame['stem'] + '.png')
        partial = {n['annotation_id'] for n in notes['annotations'] if n.get('full_housing_iou_eligible') is False}
        masks = [{'category_id': a['category_id'], 'partial': a['id'] in partial,
                  'mask': polygons_to_mask(a['segmentation'], frame['height'], frame['width'])}
                 for a in ann['annotations'] if a['image_id'] == source_image['id']]
        return masks, {'type': 'human instance polygons', 'review': 'pending',
            'partial_traffic_light_references': sum(m['partial'] for m in masks),
            'class_polygon_counts': {CLASS_NAMES[c]: sum(m['category_id'] == c for m in masks) for c in CLASS_NAMES}}
    prefix = root / 'data/external/acdc/gt/night/train/GOPR0351' / frame['stem']
    train = np.array(Image.open(str(prefix) + '_gt_labelTrainIds.png'))
    labels = np.array(Image.open(str(prefix) + '_gt_labelIds.png'))
    assert train.shape == (frame['height'], frame['width'])
    masks = []
    for category, train_id in TRAIN_IDS.items():
        mask = train == train_id
        assert np.array_equal(mask, labels == LABEL_IDS[category]), 'Cityscapes ID mapping mismatch'
        masks.append({'category_id': category, 'partial': False, 'mask': mask})
    return masks, {'type': 'semantic ground truth, four displayed classes',
        'train_id_mapping': TRAIN_IDS, 'label_id_mapping': LABEL_IDS,
        'class_pixels': {CLASS_NAMES[m['category_id']]: int(m['mask'].sum()) for m in masks},
        'unlabeled_pixels': int((train == 255).sum()),
        'sign_scope': 'traffic sign in GT; the frozen SAM prompt remains the broader sign',
        'mapping_source': 'https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py'}


def prepare_run(root):
    root = Path(root)
    config = read_json(root / 'configs/baseline.json')
    validate_config(config)
    exposure = read_json(root / 'yun_tong/configs/classical_pilot.json')
    reflection = read_json(root / 'gary/configs/li_brown_pilot.json')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = root / 'outputs/mutual/midterm' / stamp
    for name in ['inputs', 'masks', 'panels', 'comparisons']:
        (run / name).mkdir(parents=True)
    frames = selected_frames(root)
    protected = [root / f['rgb'] for f in frames]
    protected += [root / p for p in ['data/annotations/road_pilot_001/annotations.coco.json',
        'data/annotations/road_pilot_001/annotation_notes.json', 'data/pilots/road_pilot_001/review.json',
        'configs/baseline.json', 'yun_tong/configs/classical_pilot.json', 'gary/configs/li_brown_pilot.json']]
    protected += sorted((root / 'data/external/acdc/gt/night/train/GOPR0351').glob('GOPR0351_frame_000233_gt_*.png'))
    record = {'status': 'preparing', 'config': config, 'frames': frames,
        'exposure_settings': exposure, 'reflection_settings': reflection,
        'environment': environment(), 'images': [], 'pairs': [], 'gt': {},
        'protected_sha256': {str(p.relative_to(root)): sha256(p) for p in protected},
        'implementation_sha256': {p: sha256(root / p) for p in ['yun_tong/exposure/classical.py', 'gary/reflection/li_brown.py', 'sam3_baseline/model.py']},
        'sam_inference_pairs_executed': 0, 'cached_predictions_reused': 0,
        'measured_accuracy': None, 'notes': [
            'Fresh Original predictions shared between both method comparisons in this run.',
            'No resize or crop before preprocessing; outputs use round-to-nearest RGB uint8 PNG.',
            'ACDC RGB values used as supplied, without an additional color-profile conversion.',
            'Fixed pilot settings reused without tuning. Guided radius remains 16 pixels at each native resolution.',
            'GT represents semantic content, not an exposure-corrected or reflection-free RGB target.',
            'ACDC nighttime capture is in front of the windshield. Its Li-Brown output is a transfer example, not evidence of removing windshield reflection.',
            'GT class overlays and predicted instance overlays are qualitative comparisons; no cross-dataset AP is claimed.']}
    for frame in frames:
        source = root / frame['rgb']
        with Image.open(source) as image:
            assert image.size == (frame['width'], frame['height'])
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / np.float32(255)
        immutable = rgb.copy()
        background, _, info = separate(rgb, reflection['li_brown'])
        assert np.isfinite(background).all() and np.all(background >= -1e-6) and np.all(background <= rgb + 1e-6)
        frame['li_brown_iteration_trace'] = info['iteration_trace']
        _, record['gt'][frame['id']] = ground_truth(root, frame)
        for branch in BRANCHES:
            dest = run / 'inputs' / f"{frame['id']}__{branch}.png"
            stats = {}
            if branch == 'original':
                result = rgb
                shutil.copyfile(source, dest)
            elif branch in ('a_global', 'b_local'):
                branch_cfg = next(b['config'] for b in exposure['branches'] if b['id'] == branch)
                result, stats = enhance_with_diagnostics(rgb, branch_cfg)
            else:
                result = blend(rgb, background, 0.5 if branch == 'lb_half' else 1.0)
            assert result.shape == rgb.shape and result.dtype == np.float32
            assert np.isfinite(result).all() and 0 <= result.min() <= result.max() <= 1
            if branch != 'original':
                Image.fromarray(np.rint(result * 255).clip(0, 255).astype(np.uint8)).save(dest)
            assert np.array_equal(rgb, immutable)
            record['images'].append({'frame': frame['id'], 'branch': branch,
                'file': str(dest.relative_to(run)), 'sha256': sha256(dest), 'diagnostics': stats})
    record['status'] = 'images_ready'
    write_json(run / 'summary.json', record)
    write_json(root / 'mutual/latest_run.json', {'run_directory': str(run.relative_to(root))})
    return run


def run_inference(root, run, model_dir, device):
    """Execute every frame/branch/prompt anew; save masks after each actual call."""
    import torch
    from transformers.utils import logging as hf_logging
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    assert record['status'] == 'images_ready'
    torch.set_num_threads(4)
    hf_logging.set_verbosity_error()
    segmenter = None
    try:
        record.update(status='loading_model', device=device)
        write_json(run / 'summary.json', record)
        segmenter = Sam3Segmenter(Path(model_dir), record['config'], device)
        record.update(status='running', model=segmenter.details)
        for row in record['images']:
            frame = next(f for f in record['frames'] if f['id'] == row['frame'])
            assert sha256(run / row['file']) == row['sha256']
            with Image.open(run / row['file']) as source:
                image = source.convert('RGB')
            for category, prompt in enumerate(record['config']['prompts'], 1):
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
                elapsed = time.perf_counter() - tick
                predictions = [{'mask': m, 'box_xyxy': b.tolist(), 'score': float(s),
                    'category_id': category, 'prompt': prompt} for m, b, s in zip(masks, boxes, scores)]
                target = run / 'masks' / f"{row['frame']}__{row['branch']}__{prompt.replace(' ', '_')}.npz"
                save_predictions(target, predictions, image.height, image.width)
                pair = {'frame': frame['id'], 'branch': row['branch'], 'prompt': prompt,
                    'category_id': category, 'input_sha256': row['sha256'],
                    'mask_file': str(target.relative_to(run)), 'mask_sha256': sha256(target),
                    'candidate_count': len(scores), 'display_count': int((scores >= record['config']['display_threshold']).sum()),
                    'seconds': elapsed, 'cached': False}
                record['pairs'].append(pair)
                record['sam_inference_pairs_executed'] += 1
                write_json(run / 'summary.json', record)
                message = f"{len(record['pairs']):02d}/40 {frame['id']} {row['branch']} {prompt}: {pair['display_count']} masks shown"
                print(message, flush=True)
                with (run / 'progress.log').open('a') as log:
                    log.write(message + '\n')
                del inputs, outputs, chunks, masks, boxes, scores, predictions
                gc.collect()
                if device == 'mps':
                    torch.mps.empty_cache()
                elif device == 'cuda':
                    torch.cuda.empty_cache()
        assert len(record['pairs']) == 40
        record['status'] = 'inference_complete'
        write_json(run / 'summary.json', record)
        return record
    except BaseException as error:
        record.update(status='failed', error_type=type(error).__name__)
        write_json(run / 'summary.json', record)
        raise
    finally:
        del segmenter
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()


def font(size):
    for path in ['/System/Library/Fonts/Supplemental/Arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def overlay(image, items, alpha=0.38):
    """One class color per pixel, plus outlines; no invented confidence or GT score."""
    base = np.array(image.convert('RGB'))
    label = np.zeros(base.shape[:2], dtype=np.uint8)
    for item in sorted(items, key=lambda x: x.get('score', 0)):
        label[item['mask']] = item['category_id']
    rgb = base.astype(np.float32)
    for category, color in COLORS.items():
        mask = label == category
        rgb[mask] = (1 - alpha) * rgb[mask] + alpha * np.array(color)
    panel = Image.fromarray(np.rint(rgb).astype(np.uint8))
    draw = ImageDraw.Draw(panel)
    for item in items:
        mask = Image.fromarray(item['mask'].astype(np.uint8) * 255)
        boundary = mask.filter(ImageFilter.MaxFilter(3))
        boundary_array = np.array(boundary) > np.array(mask.filter(ImageFilter.MinFilter(3)))
        panel.paste(COLORS[item['category_id']], mask=Image.fromarray(boundary_array.astype(np.uint8)*255))
        if item.get('partial') and item['mask'].any():
            yy, xx = np.nonzero(item['mask'])
            x, y = int(xx.min()), int(yy.min())
            draw.text((max(0, x - 8), max(0, y - 40)), '*', fill='white', font=font(40), stroke_width=2, stroke_fill='black')
    return panel


def compose(frame, method, panels, titles, destination):
    """Portrait inputs in a row; four landscape panels in a 2x2 grid for legibility."""
    landscape = frame['width'] > frame['height']
    cols = 2 if landscape and len(panels) == 4 else len(panels)
    rows = (len(panels) + cols - 1) // cols
    pw = 960 if landscape and cols == 2 else (800 if landscape else 480)
    ph = round(pw * frame['height'] / frame['width'])
    margin, gap, top, label_height, footer = 32, 24, 148, 66, 120
    width = 2*margin + cols*pw + (cols-1)*gap
    height = top + rows*(ph+label_height) + (rows-1)*gap + footer
    canvas = Image.new('RGB', (width, height), BG)
    draw = ImageDraw.Draw(canvas)
    heading = f"{method} | {frame['title']}"
    draw.text((margin, 20), heading, fill=INK, font=font(34))
    draw.text((margin, 68), 'SAM 3 text-prompt segmentation after preprocessing', fill='#536573', font=font(25))
    x = margin
    for category, name in CLASS_NAMES.items():
        draw.rectangle((x, 109, x+22, 131), fill=COLORS[category])
        draw.text((x+31, 106), name, fill=INK, font=font(23))
        x += int(draw.textlength(name, font=font(23))) + 76
    for index, (panel, title) in enumerate(zip(panels, titles)):
        col, row = index % cols, index // cols
        x, y = margin + col*(pw+gap), top + row*(ph+label_height+gap)
        draw.text((x, y), title, fill=INK, font=font(28))
        canvas.paste(panel.resize((pw, ph), Image.Resampling.LANCZOS), (x, y+label_height))
    y = height-footer+20
    lines = ['Class colors are shared by GT and predictions. Prediction score >= 0.50; mask threshold = 0.50.']
    if frame['id'] == 'self_collected':
        lines += ['* Two traffic-light GT polygons mark visible emitters only. Human annotation review is pending.',
                  'GT is overlaid on Original. Predicted masks are overlaid on each branch input.']
    else:
        lines += ['ACDC GT shows four semantic classes; its sign label means traffic sign. SAM uses the broader prompt "sign".',
                  'Source: ACDC / ETH Zurich. Qualitative example only; no mask AP or mIoU reported.']
    for line in lines:
        assert draw.textlength(line, font=font(21)) < width-2*margin
        draw.text((margin, y), line, fill='#536573', font=font(21))
        y += 29
    canvas.save(destination, dpi=(300,300))


def render_figures(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    assert record['status'] in ('inference_complete', 'complete')
    figures = root / 'mutual/figures'
    figures.mkdir(exist_ok=True)
    result = []
    for frame in record['frames']:
        gt, _ = ground_truth(root, frame)
        with Image.open(root / frame['rgb']) as original:
            gt_panel = overlay(original, gt)
        all_panels = {}
        for branch in BRANCHES:
            row = next(i for i in record['images'] if i['frame'] == frame['id'] and i['branch'] == branch)
            shown = []
            for pair in record['pairs']:
                if pair['frame'] != frame['id'] or pair['branch'] != branch:
                    continue
                assert sha256(run / pair['mask_file']) == pair['mask_sha256']
                with np.load(run / pair['mask_file'], allow_pickle=False) as values:
                    for mask, score, cat in zip(values['masks'], values['scores'], values['category_ids']):
                        if score >= record['config']['display_threshold']:
                            shown.append({'mask': mask, 'score': float(score), 'category_id': int(cat), 'partial': False})
            with Image.open(run / row['file']) as image:
                all_panels[branch] = overlay(image, shown)
            all_panels[branch].save(run / 'panels' / f"{frame['id']}__{branch}.png")
        gt_panel.save(run / 'panels' / f"{frame['id']}__ground_truth.png")
        groups = [('exposure', ['original','a_global','b_local'], ['Ground truth','Original + SAM 3','A: Global + SAM 3','B: Local + SAM 3']),
                  ('reflection', ['original','lb_half','lb_full'], ['Ground truth','Original + SAM 3','Strength 0.5 + SAM 3','Strength 1.0 + SAM 3'])]
        for method, branches, titles in groups:
            destination = run / 'comparisons' / f"{frame['id']}_{method}.png"
            compose(frame, 'Exposure correction' if method == 'exposure' else 'Li-Brown reflection removal',
                    [gt_panel]+[all_panels[b] for b in branches], titles, destination)
            published = figures / destination.name
            shutil.copyfile(destination, published)
            result.append({'frame': frame['id'], 'method': method, 'columns': titles,
                'run_file': str(destination.relative_to(run)), 'file': str(published.relative_to(root)),
                'sha256': sha256(published)})
    record['figures'] = result
    record['status'] = 'complete'
    write_json(run / 'summary.json', record)
    write_json(root / 'mutual/figures/manifest.json', {'run_directory': str(run.relative_to(root)), 'figures': result})
    return result


def verify_run(root, run):
    root, run = Path(root), Path(run)
    record = read_json(run / 'summary.json')
    assert record['status'] == 'complete'
    assert record['sam_inference_pairs_executed'] == 40 and record['cached_predictions_reused'] == 0
    assert len({(p['frame'],p['branch'],p['prompt']) for p in record['pairs']}) == 40
    for path, digest in record['protected_sha256'].items():
        assert sha256(root/path) == digest, path
    for row in record['images']:
        assert sha256(run/row['file']) == row['sha256']
    for pair in record['pairs']:
        assert not pair['cached'] and sha256(run/pair['mask_file']) == pair['mask_sha256']
        frame = next(f for f in record['frames'] if f['id'] == pair['frame'])
        with np.load(run/pair['mask_file'],allow_pickle=False) as data:
            assert data['masks'].shape == (pair['candidate_count'],frame['height'],frame['width'])
            assert data['masks'].dtype == bool
            assert np.isfinite(data['scores']).all()
            assert int((data['scores']>=record['config']['display_threshold']).sum()) == pair['display_count']
    assert len(record['figures']) == 4
    for item in record['figures']:
        assert sha256(root/item['file']) == item['sha256']
    checks = {'status':'passed','real_inference_pairs':40,'comparison_figures':4,
        'source_images_and_gt_unchanged':True,'native_mask_grids_verified':True,
        'prediction_hashes_verified':True,'metrics_computed':False}
    write_json(run/'verification.json', checks)
    return checks
