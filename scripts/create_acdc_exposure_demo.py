"""Apply the existing exposure pilot settings to the user-selected ACDC frame.

CPU preprocessing only. Original files and GT are preserved. No SAM or AP run.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yun_tong.exposure.classical import enhance_with_diagnostics


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = ROOT / 'data/external/acdc'
    selection = json.loads((data / 'demo_selection.json').read_text())
    settings_path = ROOT / 'yun_tong/configs/classical_pilot.json'
    settings = json.loads(settings_path.read_text())
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = ROOT / 'outputs/yun_tong/acdc_demo' / selection['id'] / timestamp
    output.mkdir(parents=True, exist_ok=False)
    original = data / selection['rgb']
    for key, expected in selection['sha256'].items():
        assert sha256(data / selection[key]) == expected, key
    with Image.open(original) as image:
        assert image.mode == 'RGB'
        source = np.asarray(image, dtype=np.float32) / np.float32(255)
        source_copy = source.copy()
        size = image.size
    assert size == (selection['width'], selection['height'])
    shutil.copy2(original, output / 'original.png')
    paths = [output / 'original.png']
    rows = []
    for branch in settings['branches']:
        if branch['id'] not in ('a_global', 'b_local'):
            continue
        started = time.perf_counter()
        result, diagnostics = enhance_with_diagnostics(source, branch['config'])
        elapsed = time.perf_counter() - started
        assert result.shape == source.shape and result.dtype == np.float32
        assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
        assert np.array_equal(source, source_copy)
        quantized = np.rint(result * 255).astype(np.uint8)
        destination = output / (branch['id'] + '.png')
        Image.fromarray(quantized).save(destination)
        paths.append(destination)
        rows.append({'branch': branch['id'], 'config': branch['config'],
            'diagnostics': diagnostics, 'elapsed_seconds_single_run': elapsed,
            'output': destination.name, 'sha256': sha256(destination)})
    # Thumbnail panel preserves the original 16:9 aspect ratio.
    panel_width, panel_height, gap, margin = 640, 360, 16, 24
    canvas = Image.new('RGB', (3 * panel_width + 2 * gap + 2 * margin, 510), '#F8F9FB')
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=25)
    label_font = ImageFont.load_default(size=23)
    note_font = ImageFont.load_default(size=18)
    draw.text((margin, 16), 'ACDC night/train: GOPR0351_frame_000233', fill='#172B3A', font=title_font)
    for index, (path, title) in enumerate(zip(paths, ['Original', 'A: Global adjustment', 'B: Local adjustment'])):
        x = margin + index * (panel_width + gap)
        draw.text((x, 58), title, fill='#172B3A', font=label_font)
        with Image.open(path) as image:
            canvas.paste(image.resize((panel_width, panel_height), Image.Resampling.LANCZOS), (x, 96))
    draw.text((margin, 472), 'Fixed pilot parameters; CPU correction only. Source: ACDC, ETH Zurich. No SAM 3 or AP evaluation.', fill='#536573', font=note_font)
    canvas.save(output / 'exposure_comparison.png')
    record = {
        'image_id': selection['id'], 'dataset': 'ACDC', 'condition': 'night', 'split': 'train',
        'source_rgb': str(original.relative_to(ROOT)), 'source_sha256': sha256(original),
        'selected_gt': {key: str((data / selection[key]).relative_to(ROOT)) for key in ('labelTrainIds', 'labelIds', 'labelColor', 'invalidMask')},
        'width': size[0], 'height': size[1], 'parameters_source': str(settings_path.relative_to(ROOT)),
        'parameters_sha256': sha256(settings_path),
        'implementation_sha256': sha256(ROOT / 'yun_tong/exposure/classical.py'),
        'input_encoding': 'Original ACDC RGB PNG values divided by 255; no extra color-profile conversion.',
        'output_encoding': 'round-to-nearest RGB uint8 PNG; no geometric change',
        'settings_scope': 'Existing pilot parameters reused without tuning on this image. Guided radius stays 16 pixels at native 1920x1080 resolution.',
        'sam_inference_performed': False, 'metrics_computed': False,
        'source_and_gt_unchanged': True, 'branches': rows,
        'comparison': 'exposure_comparison.png',
    }
    for key, expected in selection['sha256'].items():
        assert sha256(data / selection[key]) == expected, key
    assert sha256(output / 'original.png') == selection['sha256']['rgb']
    (output / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
    latest = {'image_id': selection['id'], 'run_directory': str(output.relative_to(ROOT)),
        'comparison': str((output / 'exposure_comparison.png').relative_to(ROOT)),
        'summary': str((output / 'summary.json').relative_to(ROOT))}
    (output.parent / 'latest.json').write_text(json.dumps(latest, indent=2) + '\n')
    print(json.dumps(latest), flush=True)


if __name__ == '__main__':
    main()
