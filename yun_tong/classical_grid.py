"""CPU-only proposal grid; independent of the frozen 06 SAM pilot records."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import math
import shutil
import warnings

import numpy as np
from PIL import Image

from sam3_baseline.common import environment, read_json, sha256, write_json
from .exposure.classical import ExposureConfig, enhance_with_diagnostics
from .exposure.pilot import source_hashes


def encoded_y(rgb):
    """Display-encoded luma, in the same numeric units as the RGB input."""
    x = np.asarray(rgb, dtype=np.float64)
    return .2126*x[..., 0] + .7152*x[..., 1] + .0722*x[..., 2]


def write_rows(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _render_grid(output, record, frame_index, method, kind):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    frame = record['input_images'][frame_index]
    settings = record['grid']
    with Image.open(output/'originals'/frame['file_name']) as im:
        original_y = encoded_y(np.asarray(im.convert('RGB')))
    fig, axes = plt.subplots(3, 3, figsize=(8, 14), layout='constrained')
    norm = TwoSlopeNorm(vmin=-record['delta_limit'], vcenter=0, vmax=record['delta_limit'])
    for row_index, gamma in enumerate(settings['gamma']):
        for col_index, strength in enumerate(settings['highlight_strength']):
            row = next(r for r in record['rows'] if (r['file_name'],r['method'],r['gamma'],r['highlight_strength']) ==
                       (frame['file_name'],method,gamma,strength))
            with Image.open(output/row['output_file']) as im:
                pixels = np.asarray(im.convert('RGB'))
            ax = axes[row_index,col_index]
            if kind == 'rgb':
                ax.imshow(pixels, interpolation='nearest')
            else:
                heatmap = ax.imshow(encoded_y(pixels)-original_y, cmap='RdBu_r', norm=norm, interpolation='nearest')
            identity = ' | identity' if gamma == 1 and strength == 0 else ''
            ax.set_title(f'gamma={gamma:g}, a={strength:g}{identity}', fontsize=10)
            ax.set_axis_off()
    if kind == 'delta':
        bar = fig.colorbar(heatmap, ax=list(axes.ravel()), shrink=.65, pad=.015)
        bar.set_label('Signed ΔY: darker (blue) / unchanged (white) / brighter (red)', fontsize=9)
    name = 'A global' if method == 'global' else 'B local'
    subtitle = 'RGB preview: rows = gamma; columns = highlight strength a' if kind == 'rgb' else 'Processed − original luma (0–255); shared scale across all 90 outputs'
    fig.suptitle(f'{frame["file_name"]} | {name}\n{subtitle}', fontsize=11)
    stem = f'{frame_index+1:02d}_{method}_{kind}'
    full = output/'figures'/f'{stem}.png'
    fig.savefig(full, dpi=150, facecolor='white')
    plt.close(fig)
    preview = output/'previews'/f'{stem}.jpg'
    with Image.open(full) as im:
        im = im.convert('RGB')
        im.thumbnail((768, 1600), Image.Resampling.LANCZOS)
        im.save(preview, quality=85, subsampling=0)
    return {'file_name':frame['file_name'], 'method':method, 'kind':kind,
            'figure_file':str(full.relative_to(output)), 'preview_file':str(preview.relative_to(output))}


def run_grid(root):
    root = Path(root)
    plan_path = root/'yun_tong/configs/exposure_plan.json'
    task_path = root/'data/pilots/road_pilot_001/task.json'
    plan, task = read_json(plan_path), read_json(task_path)
    grid, local = plan['classical_grid'], plan['local_initial']
    assert grid['gamma'] == [.85, 1., 1.15] and grid['highlight_strength'] == [0., 1., 2.]
    assert task['split'] == 'development' and len(task['images']) == 5
    protected = ['data/pilots/road_pilot_001/review.json',
                 'data/annotations/road_pilot_001/annotations.coco.json',
                 'data/annotations/road_pilot_001/annotation_notes.json',
                 'results/road_prompt_check/summary.json', 'results/classical_exposure/summary.json']
    protected_hashes = {p:sha256(root/p) for p in protected}
    previous = read_json(root/'results/classical_exposure/summary.json')
    assert previous['implementation_sha256'] == source_hashes()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = root/'outputs/yun_tong/classical_grid'/stamp
    output.mkdir(parents=True, exist_ok=False)
    for folder in ['inputs','originals','figures','previews']:
        (output/folder).mkdir()
    record = {'status':'running', 'source_run_id':stamp, 'purpose':'CPU-only full proposal grid; no best-parameter selection',
              'grid':grid, 'local_settings':local, 'input_images':task['images'], 'split':task['split'],
              'plan_sha256':sha256(plan_path), 'task_sha256':sha256(task_path),
              'grid_implementation_sha256':sha256(Path(__file__)), 'exposure_implementation_sha256':source_hashes(),
              'protected_sha256':protected_hashes, 'environment':environment(),
              'model_inference_executed':0, 'measured_accuracy':None, 'selected_parameters':None,
              'model_input_encoding':'RGB float32 -> round to RGB uint8 lossless PNG; no resizing',
              'preview_encoding':'Downscaled JPEG grids for viewing only; full figures PNG and inputs PNG remain local',
              'rows':[], 'paired_comparisons':[], 'identity_checks':[], 'pilot_reproduction_checks':[],
              'warnings':[], 'figures':[], 'all_outputs_finite_bounded_same_grid':True}
    write_json(output/'summary.json',record)
    warning_messages = set()
    max_abs_delta = 0.
    try:
        for frame in task['images']:
            source = task_path.parent/'images'/frame['file_name']
            assert sha256(source) == frame['sha256']
            shutil.copyfile(source, output/'originals'/frame['file_name'])
            with Image.open(source) as im:
                assert im.size == (frame['width'],frame['height'])
                original_u8 = np.asarray(im.convert('RGB'))
            original = original_u8.astype(np.float32)/255
            original_y = encoded_y(original_u8)
            dark, bright = original_y < 25.5, original_y > 191.25
            for method in ['global','local']:
                for gamma in grid['gamma']:
                    for strength in grid['highlight_strength']:
                        config = ExposureConfig(method=method,gamma=gamma,highlight_strength=strength,
                            highlight_knee=grid['highlight_knee'],guided_radius=local['guided_radius'],
                            guided_regularization=local['guided_regularization'],epsilon=local['epsilon'])
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always',RuntimeWarning)
                            result, diagnostics = enhance_with_diagnostics(original,config)
                        warning_messages.update(f'{w.category.__name__}: {w.message}' for w in caught)
                        assert result.dtype == np.float32 and result.shape == original.shape
                        assert np.isfinite(result).all() and result.min() >= 0 and result.max() <= 1
                        pixels = np.rint(result*255).clip(0,255).astype(np.uint8)
                        filename = f'{method}__g{gamma:g}__a{strength:g}__{Path(frame["file_name"]).stem}.png'
                        destination = output/'inputs'/filename
                        Image.fromarray(pixels).save(destination)
                        y = encoded_y(pixels); delta = y-original_y
                        max_abs_delta = max(max_abs_delta,float(np.abs(delta).max()))
                        row = {'file_name':frame['file_name'],'method':method,'gamma':gamma,'highlight_strength':strength,
                               'output_file':str(destination.relative_to(output)), 'output_sha256':sha256(destination),
                               'mean_luma_0_255':float(y.mean()), 'mean_delta_y':float(delta.mean()),
                               'mean_abs_delta_y':float(np.abs(delta).mean()),
                               'min_delta_y':float(delta.min()),'max_delta_y':float(delta.max()),
                               'fraction_brighter_gt_1':float((delta>1).mean()),
                               'fraction_darker_lt_minus_1':float((delta < -1).mean()),
                               'source_dark_roi_mean_y':float(y[dark].mean()) if dark.any() else None,
                               'source_bright_roi_mean_y':float(y[bright].mean()) if bright.any() else None,
                               'config':asdict(config), **diagnostics}
                        record['rows'].append(row)
                        if gamma == 1 and strength == 0:
                            error = float(np.max(np.abs(result-original)))
                            exact = bool(np.array_equal(pixels,original_u8))
                            assert exact and error <= 1e-7
                            record['identity_checks'].append({'file_name':frame['file_name'],'method':method,
                                                             'float_max_error':error,'pixels_exact':exact})
                        pilot_branch = {('global',.85,0.):'gamma_only',('global',.85,1.):'a_global',
                                        ('local',.85,1.):'b_local'}.get((method,gamma,strength))
                        if pilot_branch:
                            old = next(r for r in previous['images'] if r['file_name']==frame['file_name'] and r['branch']==pilot_branch)
                            assert row['output_sha256'] == old['input_sha256']
                            record['pilot_reproduction_checks'].append({'file_name':frame['file_name'],'branch':pilot_branch,'png_hash_matches':True})
                        if method == 'local':
                            other = next(r for r in record['rows'] if (r['file_name'],r['method'],r['gamma'],r['highlight_strength']) ==
                                         (frame['file_name'],'global',gamma,strength))
                            with Image.open(output/other['output_file']) as im:
                                global_rgb = np.asarray(im.convert('RGB')).astype(np.float64)
                            difference = np.abs(pixels.astype(np.float64)-global_rgb)
                            record['paired_comparisons'].append({'file_name':frame['file_name'],'gamma':gamma,'highlight_strength':strength,
                                'mean_abs_rgb_difference_0_255':float(difference.mean()),
                                'fraction_pixels_any_channel_diff_gt_2':float((difference.max(axis=2)>2).mean())})
            write_json(output/'summary.json',record)
            print(f'{len(record["rows"]):02d}/90 CPU images: {frame["file_name"]}',flush=True)
        record['warnings'] = sorted(warning_messages)
        record['delta_limit'] = max(1,math.ceil(max_abs_delta))
        for index in range(len(task['images'])):
            for method in ['global','local']:
                for kind in ['rgb','delta']:
                    record['figures'].append(_render_grid(output,record,index,method,kind))
            print(f'Grids rendered: {index+1}/5 frames',flush=True)
        assert len(record['rows']) == 90 and len(record['paired_comparisons']) == 45
        assert len(record['identity_checks']) == 10 and len(record['pilot_reproduction_checks']) == 15
        assert all(sha256(root/p)==digest for p,digest in protected_hashes.items())
        write_rows(output/'image_diagnostics.csv',[{k:v for k,v in r.items() if k!='config'} for r in record['rows']])
        write_rows(output/'global_local_comparison.csv',record['paired_comparisons'])
        record['artifacts_sha256'] = {str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='summary.json'}
        record['status'] = 'complete'
        write_json(output/'summary.json',record)
        return output,record
    except BaseException as exc:
        record.update(status='failed',error_type=type(exc).__name__)
        write_json(output/'summary.json',record)
        raise


def export_grid(run_dir, destination):
    """Curate compact previews and numeric provenance; retain all full images locally."""
    run_dir,destination = Path(run_dir),Path(destination)
    record = read_json(run_dir/'summary.json')
    assert record['status']=='complete' and record['model_inference_executed']==0
    for name,digest in record['artifacts_sha256'].items():
        assert (run_dir/name).resolve().is_relative_to(run_dir.resolve())
        assert sha256(run_dir/name)==digest
    destination.mkdir(parents=True,exist_ok=False)
    keep = [n for n in record['artifacts_sha256'] if n.startswith('previews/') or n.endswith('.csv')]
    for name in keep:
        target = destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(run_dir/name,target)
    record['raw_artifacts_sha256'] = {n:h for n,h in record['artifacts_sha256'].items() if n not in keep}
    record['artifacts_sha256'] = {n:record['artifacts_sha256'][n] for n in keep}
    record['full_resolution_inputs_and_figures_in_repository'] = False
    write_json(destination/'summary.json',record)
    return record
