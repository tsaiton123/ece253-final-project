"""Composition order, fixed GT, prompt coverage and interruption/replay contracts.

Synthetic SAM masks below test accounting, not model quality or real inference.
"""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import mutual.combined as runner
from sam3_baseline.common import read_json, write_json, sha256
from evaluation.semantic import scores_from_confusion
from tests.test_self_collected57 import FakeSAM

ROOT = Path(__file__).resolve().parents[1]


class CompositionTests(unittest.TestCase):
    def test_cpu_environment_records_missing_optional_adapter_packages(self):
        with patch.object(runner, 'environment', return_value={'packages':{}}), \
             patch.object(runner.importlib.metadata, 'version', side_effect=runner.importlib.metadata.PackageNotFoundError):
            env=runner._environment()
        self.assertEqual(env['packages'],{'scipy':None,'einops':None,'timm':None})

    def test_components_selected_only_from_complete_training(self):
        d = read_json(ROOT / 'mutual/results/acdc_train400/metrics.json')
        self.assertEqual(runner.select_components(d), ('b_local', 'lb_half'))
        d['scope'] = 'full_night_val106'
        with self.assertRaises(ValueError): runner.select_components(d)
        runner.verify_protocol(ROOT)

    def test_second_stage_reestimated_on_quantized_first_stage(self):
        x = np.linspace(.01, .99, 24, dtype=np.float32).reshape(2, 4, 3)
        saved = x.copy(); reflection_inputs = []
        def exposure(y, config): return y * np.float32(.5), {}
        def reflection(y, config):
            reflection_inputs.append(y.copy())
            return y * y, np.zeros_like(y), {}
        with patch.object(runner, 'enhance_with_diagnostics', exposure), patch.object(runner, 'separate', reflection):
            mid, result, _ = runner.compose(x, {}, {})
        E = np.rint(x * .5 * 255).astype(np.uint8)
        np.testing.assert_array_equal(reflection_inputs[0], E.astype(np.float32) / np.float32(255))
        np.testing.assert_array_equal(reflection_inputs[1], x)
        np.testing.assert_array_equal(mid[runner.BRANCHES[0]], E)
        np.testing.assert_array_equal(x, saved)
        self.assertFalse(np.array_equal(*result.values()))
        for pixels in (*mid.values(), *result.values()):
            self.assertEqual(pixels.shape, x.shape); self.assertEqual(pixels.dtype, np.uint8)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.run = self.root / 'outputs/test'
        for folder in ('inputs', 'intermediates', 'targets', 'masks', 'semantic', 'figures'):
            (self.run / folder).mkdir(parents=True)
        FakeSAM.calls = []; FakeSAM.fail_at = None

    def fixture(self, dataset='self_collected57', full=False):
        five = dataset == 'self_collected57'
        n = 5 if five else 4
        count = 57 if full else 2
        config = read_json(ROOT / ('mutual/configs/self_collected57_sam.json' if five else 'configs/baseline.json'))
        frames, targets, images, intermediate = [], [], [], []
        group_counts = {}
        for i in range(count):
            fid = f'image{i:03}'
            group = ('road_windshield' if i < (41 if full else 1) else 'helicopter_demo') if five else 'acdc_val106'
            frames.append({'id': fid, 'height': 40, 'width': 48, 'group': group, 'sequence': group})
            gt = np.zeros((40,48), np.uint8)
            for c in range(1, n+1): gt[(c-1)*8:c*8] = c
            gt[0,0] = 255
            counts = np.diag(np.bincount(gt[gt!=255], minlength=n+1)).astype(np.int64)
            group_counts[group] = group_counts.get(group, np.zeros_like(counts)) + counts
            p = self.run / 'targets' / f'{fid}.png'; runner._png(p, gt)
            targets.append({'frame':fid,'file':str(p.relative_to(self.run)),'sha256':sha256(p)})
            for b in runner.BRANCHES:
                for folder, target in [('inputs',images),('intermediates',intermediate)]:
                    p=self.run/folder/f'{fid}_{b}.png';runner._png(p,np.zeros((40,48,3),np.uint8))
                    target.append({'frame':fid,'branch':b,'file':str(p.relative_to(self.run)),
                                   'sha256':sha256(p),'preprocessing_seconds':0.0})
        model = {'backend':'synthetic_only','processor':{'size':[40,48]}}
        names = dict(enumerate(config['prompts'],1))
        prior = {g:{b:scores_from_confusion(c,names) for b in runner.REFERENCES} for g,c in group_counts.items()}
        reference = {'model':model,'results':prior if five else prior['acdc_val106'],
                     'per_image':[{'frame':f['id'],'branch':b,'mIoU':1.,'classes_with_union':n,
                                   **{name+'_IoU':1. for name in config['prompts']}}
                                  for f in frames for b in runner.REFERENCES]}
        write_json(self.root/'reference.json',reference)
        record={'dataset':dataset,'smoke':not full,'frames':frames,'config':config,
                'branches':list(runner.BRANCHES),'targets':targets,'images':images,'intermediates':intermediate,
                'pairs':[],'protected_sha256':{},'expected_images':count*2,'expected_predictions':count*2*n,
                'reference_metrics':'reference.json','model':None,'signature':'synthetic-only',
                'status':'images_ready','public_directory':'outputs/public','settings':{'limitations':['synthetic test']},
                'analysis_status':'synthetic_only','selection_policy':'synthetic_only'}
        write_json(self.run/'summary.json',record)
        return record,reference

    def inference(self, reference):
        with patch.object(runner,'check_inference_environment',return_value=(reference,{'synthetic':True})), \
             patch.object(runner,'Sam3Segmenter',FakeSAM),patch.object(runner,'load_segmenter',FakeSAM), \
             patch.object(runner,'postprocess_chunks',side_effect=lambda p,o,h,w,c:[o]), \
             patch.object(runner,'_cleanup'):
            return runner.run_inference(self.root,self.run,'unused')

    def test_interrupt_resume_and_zero_query_replay_five_prompts(self):
        record,reference=self.fixture()
        FakeSAM.fail_at=3
        with self.assertRaises(KeyboardInterrupt): self.inference(reference)
        saved=read_json(self.run/'summary.json')
        self.assertEqual(len(saved['pairs']),3)
        FakeSAM.fail_at=None
        done=self.inference(reference)
        self.assertEqual(len(done['pairs']),20);self.assertEqual(len(FakeSAM.calls),20)
        self.inference(reference);self.assertEqual(len(FakeSAM.calls),20)
        metrics=runner.evaluate_run(self.root,self.run)
        for row in metrics['summary']: self.assertAlmostEqual(row['mIoU_percent'],90.0)
        self.assertTrue(all(r['ignored_pixels']==1 for r in metrics['ground_truth_support']))
        self.assertTrue(all(r['origin']=='new_composition' for r in metrics['summary']))
        self.assertEqual(len(metrics['matched_per_image']),10)

    def test_four_prompt_scope_and_incomplete_scores_rejected(self):
        record,reference=self.fixture('acdc_val106')
        with self.assertRaisesRegex(ValueError,'Incomplete coverage'): runner.evaluate_run(self.root,self.run)
        self.inference(reference)
        metrics=runner.evaluate_run(self.root,self.run)
        self.assertEqual(len(FakeSAM.calls),16)
        self.assertNotIn('tree',metrics['results']['acdc_val106'][runner.BRANCHES[0]]['per_class'])
        self.assertEqual(metrics['summary'][0]['mIoU_percent'],100.0)

    def test_full57_pools_counts_and_reuses_three_reference_scores(self):
        _,reference=self.fixture(full=True)
        self.inference(reference)
        metrics=runner.evaluate_run(self.root,self.run)
        self.assertEqual(metrics['coverage']['fresh_predictions'],570)
        self.assertEqual(len(metrics['summary']),10)
        for r in metrics['summary']:
            self.assertEqual(r['images'],41 if r['group']=='road_windshield' else 16)
            self.assertAlmostEqual(r['mIoU_percent'],100 if r['branch'] in runner.REFERENCES else 90)
            self.assertAlmostEqual(r['delta_vs_original_pp'],0 if r['branch'] in runner.REFERENCES else -10)

    def test_duplicate_wrong_prompt_and_modified_intermediate_rejected(self):
        record,reference=self.fixture()
        self.inference(reference)
        saved=read_json(self.run/'summary.json')
        wrong=copy.deepcopy(saved);wrong['pairs'][0]['prompt']='car wrong'
        with self.assertRaisesRegex(ValueError,'Wrong prompt'): runner.validate_coverage(wrong)
        wrong=copy.deepcopy(saved);wrong['pairs'].append(wrong['pairs'][0])
        with self.assertRaisesRegex(ValueError,'Duplicate'): runner.validate_coverage(wrong)
        path=self.run/record['intermediates'][0]['file'];path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'): runner.verify_outputs(self.run,saved)


if __name__ == '__main__': unittest.main()
