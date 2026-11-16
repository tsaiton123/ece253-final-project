"""Notebook 07: fixed tone curve, nine local-filter settings; no model use."""
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
import math
import shutil
import warnings

import numpy as np
from PIL import Image

from sam3_baseline.common import environment, read_json, sha256, write_json
from .classical_grid import encoded_y, write_rows, export_grid
from .exposure.classical import ExposureConfig, enhance, enhance_with_diagnostics, guided_base, luma
from .exposure.pilot import source_hashes


def implementation_hashes():
    return {'local_sensitivity.py':sha256(Path(__file__)),
            'classical_grid.py':sha256(Path(__file__).with_name('classical_grid.py')),
            **{f'exposure/{name}':digest for name,digest in source_hashes().items()}}


def _save_figure(fig, output, stem):
    import matplotlib.pyplot as plt
    full = output/'figures'/f'{stem}.png'
    fig.savefig(full,dpi=150,facecolor='white')
    plt.close(fig)
    preview = output/'previews'/f'{stem}.jpg'
    with Image.open(full) as im:
        im = im.convert('RGB')
        im.thumbnail((768,1600),Image.Resampling.LANCZOS)
        im.save(preview,quality=85,subsampling=0)
    return {'figure_file':str(full.relative_to(output)), 'preview_file':str(preview.relative_to(output))}


def _plots(output, record, frame_index):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    frame = record['input_images'][frame_index]
    control = next(c for c in record['controls'] if c['file_name']==frame['file_name'])
    with Image.open(output/control['original_file']) as im: original = np.asarray(im.convert('RGB'))
    with Image.open(output/control['global_file']) as im: global_rgb = np.asarray(im.convert('RGB'))
    original_y, global_y = encoded_y(original), encoded_y(global_rgb)
    fig,axes=plt.subplots(1,2,figsize=(7,7),layout='constrained')
    for ax,pixels,title in zip(axes,[original,global_rgb],['Original','Global: gamma=0.85, a=2']):
        ax.imshow(pixels,interpolation='nearest');ax.set_title(title,fontsize=11);ax.set_axis_off()
    fig.suptitle(frame['file_name'],fontsize=11)
    figures=[{'file_name':frame['file_name'],'kind':'controls',**_save_figure(fig,output,f'{frame_index+1:02d}_controls')}]
    titles={'rgb':'Local RGB; gamma=0.85, a=2', 'base':'Local base B (0–255); grayscale fixed across all settings',
            'base_delta':'B − original Y (0–255); signed shared scale',
            'output_delta':'Local output Y − original Y (0–255); signed shared scale',
            'global_delta':'Local output Y − global output Y (0–255); signed shared scale'}
    for kind in titles:
        fig,axes=plt.subplots(3,3,figsize=(8,14),layout='constrained')
        limit = record['delta_limits'].get(kind)
        norm = None if limit is None else TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
        for row_index,radius in enumerate(record['config']['guided_radius']):
            for col_index,regularization in enumerate(record['config']['guided_regularization']):
                row=next(r for r in record['rows'] if (r['file_name'],r['guided_radius'],r['guided_regularization']) ==
                         (frame['file_name'],radius,regularization))
                with Image.open(output/row['output_file']) as im: pixels=np.asarray(im.convert('RGB'))
                with np.load(output/row['base_file']) as data: base=data['base']*255
                ax=axes[row_index,col_index]
                if kind=='rgb': ax.imshow(pixels,interpolation='nearest')
                elif kind=='base': ax.imshow(base,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
                else:
                    values={'base_delta':base-original_y,'output_delta':encoded_y(pixels)-original_y,
                            'global_delta':encoded_y(pixels)-global_y}[kind]
                    heatmap=ax.imshow(values,cmap='RdBu_r',norm=norm,interpolation='nearest')
                baseline=' | baseline' if radius==16 and regularization==.001 else ''
                ax.set_title(f'r={radius}, reg={regularization:g}{baseline}',fontsize=9)
                ax.set_axis_off()
        if norm is not None:
            bar=fig.colorbar(heatmap,ax=list(axes.ravel()),shrink=.65,pad=.015)
            bar.set_label('Signed luma difference: negative (blue) / zero (white) / positive (red)',fontsize=9)
        fig.suptitle(f'{frame["file_name"]}\n{titles[kind]}\nRows: radius 16 / 32 / 64; columns: regularization .001 / .01 / .1',fontsize=10)
        figures.append({'file_name':frame['file_name'],'kind':kind,**_save_figure(fig,output,f'{frame_index+1:02d}_{kind}')})
    return figures


def run_sensitivity(root):
    root=Path(root);config_path=root/'yun_tong/configs/local_sensitivity.json'
    config=read_json(config_path);task_path=root/config['batch']/'task.json';task=read_json(task_path)
    assert task['split']=='development' and len(task['images'])==5
    assert config['gamma']==.85 and config['highlight_strength']==2
    assert config['guided_radius']==[16,32,64] and config['guided_regularization']==[.001,.01,.1]
    baseline=config['baseline'];previous=read_json(root/'results/classical_exposure_grid/summary.json')
    protected=['data/pilots/road_pilot_001/review.json','data/annotations/road_pilot_001/annotations.coco.json',
               'data/annotations/road_pilot_001/annotation_notes.json','results/road_prompt_check/summary.json',
               'results/classical_exposure/summary.json','results/classical_exposure_grid/summary.json',
               'yun_tong/notebooks/06_classical_exposure.ipynb','yun_tong/configs/exposure_plan.json']
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output=root/'outputs/yun_tong/local_sensitivity'/stamp;output.mkdir(parents=True,exist_ok=False)
    for folder in ['controls','inputs','bases','figures','previews']:(output/folder).mkdir()
    record={'status':'running','source_run_id':stamp,'config':config,'config_sha256':sha256(config_path),
            'input_images':task['images'],'task_sha256':sha256(task_path),'split':task['split'],
            'implementation_sha256':implementation_hashes(),'environment':environment(),
            'protected_sha256':{p:sha256(root/p) for p in protected},
            'model_inference_executed':0,'measured_accuracy':None,'selected_parameters':None,
            'base_storage':'Lossless float64 NPZ, normalized 0-1 encoded luma; used for diagnostic plots only',
            'preview_encoding':'Downscaled JPEG viewing grids; full PNG figures and RGB inputs remain local',
            'all_outputs_finite_bounded_same_grid':True,'controls':[],'rows':[],'identity_checks':[],
            'reproduction_checks':[],'luma_reference_checks':[],'warnings':[],'figures':[]}
    write_json(output/'summary.json',record);all_warnings=set()
    max_differences={kind:0. for kind in ['base_delta','output_delta','global_delta']}
    fixed={'gamma':config['gamma'],'highlight_strength':config['highlight_strength'],
           'highlight_knee':config['highlight_knee'],'epsilon':config['epsilon']}
    try:
        for frame in task['images']:
            source=task_path.parent/'images'/frame['file_name'];assert sha256(source)==frame['sha256']
            original_file=f'controls/original__{frame["file_name"]}'
            shutil.copyfile(source,output/original_file)
            with Image.open(source) as im:
                assert im.size==(frame['width'],frame['height'])
                original_u8=np.asarray(im.convert('RGB'))
            original=original_u8.astype(np.float32)/255;original_y=encoded_y(original_u8)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',RuntimeWarning)
                y=luma(original)
                reference_error=float(np.max(np.abs(y-encoded_y(original))))
                assert np.isfinite(y).all() and reference_error<=5e-16
                record['luma_reference_checks'].append({'file_name':frame['file_name'],'max_abs_error':reference_error})
                global_result,global_diagnostics=enhance_with_diagnostics(original,ExposureConfig(method='global',**fixed))
                global_rgb=np.rint(global_result*255).astype(np.uint8);global_y=encoded_y(global_rgb)
                global_file=f'controls/global__{frame["file_name"]}';Image.fromarray(global_rgb).save(output/global_file)
                previous_global=next(r for r in previous['rows'] if (r['file_name'],r['method'],r['gamma'],r['highlight_strength'])==
                                     (frame['file_name'],'global',config['gamma'],config['highlight_strength']))
                assert sha256(output/global_file)==previous_global['output_sha256']
                record['reproduction_checks'].append({'file_name':frame['file_name'],'method':'global','png_hash_matches':True})
                dark,bright=original_y<25.5,original_y>191.25
                record['controls'].append({'file_name':frame['file_name'],'original_file':original_file,
                    'global_file':global_file,'original_sha256':sha256(source),'global_sha256':sha256(output/global_file),
                    'original_dark_roi_mean_y':float(original_y[dark].mean()),'original_bright_roi_mean_y':float(original_y[bright].mean()),
                    'global_dark_roi_mean_y':float(global_y[dark].mean()),'global_bright_roi_mean_y':float(global_y[bright].mean()),
                    **global_diagnostics})
                baseline_rgb=None
                for radius in config['guided_radius']:
                    for regularization in config['guided_regularization']:
                        setting=ExposureConfig(method='local',guided_radius=radius,guided_regularization=regularization,**fixed)
                        base=guided_base(y,radius,regularization)
                        assert base.shape==y.shape and np.isfinite(base).all() and base.min()>=0 and base.max()<=1
                        result,diagnostics=enhance_with_diagnostics(original,setting)
                        assert result.shape==original.shape and result.dtype==np.float32
                        assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1
                        pixels=np.rint(result*255).clip(0,255).astype(np.uint8);out_y=encoded_y(pixels)
                        stem=f'r{radius}__reg{regularization:g}__{Path(frame["file_name"]).stem}'
                        image_file=f'inputs/{stem}.png';base_file=f'bases/{stem}.npz'
                        Image.fromarray(pixels).save(output/image_file);np.savez_compressed(output/base_file,base=base)
                        if (radius,regularization)==(baseline['guided_radius'],baseline['guided_regularization']):
                            baseline_rgb=pixels.copy()
                            old=next(r for r in previous['rows'] if (r['file_name'],r['method'],r['gamma'],r['highlight_strength'])==
                                     (frame['file_name'],'local',config['gamma'],config['highlight_strength']))
                            assert sha256(output/image_file)==old['output_sha256']
                            record['reproduction_checks'].append({'file_name':frame['file_name'],'method':'local_baseline','png_hash_matches':True})
                        assert baseline_rgb is not None
                        identity=enhance(original,ExposureConfig(method='local',gamma=1,highlight_strength=0,
                            highlight_knee=config['highlight_knee'],epsilon=config['epsilon'],guided_radius=radius,guided_regularization=regularization))
                        identity_error=float(np.max(np.abs(identity-original)))
                        exact=bool(np.array_equal(np.rint(identity*255).astype(np.uint8),original_u8))
                        assert exact and identity_error<=1e-7
                        record['identity_checks'].append({'file_name':frame['file_name'],'radius':radius,'regularization':regularization,
                                                         'float_max_error':identity_error,'pixels_exact':exact})
                        base_delta=base*255-original_y;out_delta=out_y-original_y;vs_global=out_y-global_y
                        for kind,delta in [('base_delta',base_delta),('output_delta',out_delta),('global_delta',vs_global)]:
                            max_differences[kind]=max(max_differences[kind],float(np.abs(delta).max()))
                        difference=np.abs(pixels.astype(np.int16)-global_rgb.astype(np.int16))
                        record['rows'].append({'file_name':frame['file_name'],'guided_radius':radius,'guided_regularization':regularization,
                            'config':asdict(setting),'output_file':image_file,'output_sha256':sha256(output/image_file),
                            'base_file':base_file,'base_sha256':sha256(output/base_file),
                            'base_mean_abs_delta_y':float(np.abs(base_delta).mean()),'base_min_delta_y':float(base_delta.min()),'base_max_delta_y':float(base_delta.max()),
                            'mean_abs_rgb_vs_global':float(difference.mean()),'fraction_pixels_rgb_vs_global_gt2':float((difference.max(axis=2)>2).mean()),
                            'mean_abs_rgb_vs_local_baseline':float(np.abs(pixels.astype(np.int16)-baseline_rgb.astype(np.int16)).mean()),
                            'mean_delta_y':float(out_delta.mean()),'min_delta_y':float(out_delta.min()),'max_delta_y':float(out_delta.max()),
                            'mean_delta_y_vs_global':float(vs_global.mean()),'min_delta_y_vs_global':float(vs_global.min()),'max_delta_y_vs_global':float(vs_global.max()),
                            'fraction_brighter_gt1':float((out_delta>1).mean()),'fraction_darker_lt_minus1':float((out_delta < -1).mean()),
                            'source_dark_roi_mean_y':float(out_y[dark].mean()),'source_bright_roi_mean_y':float(out_y[bright].mean()),**diagnostics})
                all_warnings.update(f'{w.category.__name__}: {w.message}' for w in caught)
            write_json(output/'summary.json',record)
            print(f'{len(record["rows"]):02d}/45 local outputs + identity checks: {frame["file_name"]}',flush=True)
        record['warnings']=sorted(all_warnings)
        record['delta_limits']={kind:max(1,math.ceil(value)) for kind,value in max_differences.items()}
        for frame_index in range(len(task['images'])):
            record['figures'].extend(_plots(output,record,frame_index))
            print(f'Controls and five diagnostic grids: {frame_index+1}/5 frames',flush=True)
        assert len(record['rows'])==45 and len(record['identity_checks'])==45 and len(record['reproduction_checks'])==10
        assert all(sha256(root/p)==digest for p,digest in record['protected_sha256'].items())
        write_rows(output/'local_diagnostics.csv',[{k:v for k,v in row.items() if k!='config'} for row in record['rows']])
        write_rows(output/'controls.csv',record['controls'])
        record['artifacts_sha256']={str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='summary.json'}
        record['status']='complete';write_json(output/'summary.json',record)
        return output,record
    except BaseException as exc:
        record.update(status='failed',error_type=type(exc).__name__);write_json(output/'summary.json',record);raise


def load_saved(root,directory):
    root,directory=Path(root),Path(directory);record=read_json(directory/'summary.json')
    assert record['status']=='complete' and record['model_inference_executed']==0
    assert record['config']==read_json(root/'yun_tong/configs/local_sensitivity.json')
    assert record['config_sha256']==sha256(root/'yun_tong/configs/local_sensitivity.json')
    assert record['implementation_sha256']==implementation_hashes()
    assert record['task_sha256']==sha256(root/record['config']['batch']/'task.json')
    for name,digest in record['protected_sha256'].items():assert sha256(root/name)==digest
    for name,digest in record['artifacts_sha256'].items():
        assert (directory/name).resolve().is_relative_to(directory.resolve())
        assert sha256(directory/name)==digest
    return record


def export_sensitivity(run_dir,destination):
    return export_grid(run_dir,destination)
