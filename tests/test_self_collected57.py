"""Five-prompt execution, interruption/resume and native-grid scoring contract."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import mutual.self_collected57 as runner
from sam3_baseline.categories import PROMPTS, LABEL_SCHEMA, TREE_PROMPTS
from sam3_baseline.common import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


class Query(dict):
    def to(self, device):
        return self


class FakeSAM:
    """Deterministic masks; only the fifth query undersegments its GT stripe."""
    calls = []
    fail_at = None

    def __init__(self, model_dir, config, device):
        self.config = config
        self.provenance = {'fixture': 'no-real-model'}
        self.details = {'backend': 'synthetic_only', 'processor': {'size': (40, 48)}}
        self.processor = lambda **kw: Query(prompt=kw['text'], height=kw['images'].height, width=kw['images'].width)

    def model(self, prompt, height, width):
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise KeyboardInterrupt('synthetic interruption')
        self.calls.append(prompt)
        category = TREE_PROMPTS.index(prompt) + 1
        masks = np.zeros((1, height, width), bool)
        start = (category - 1) * 8
        masks[:, start:start + (4 if category == 5 else 8), :] = True
        return masks, np.zeros((1, 4), np.float32), np.array([.9], np.float32)

    def synchronize(self):
        pass


class SelfCollected57Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / 'outputs/mutual/self_collected57_smoke/test'
        for folder in ('inputs', 'masks', 'targets', 'semantic', 'figures'):
            (self.run / folder).mkdir(parents=True)
        config = runner.five_class_config(ROOT)
        frames, targets, images = [], [], []
        for i, group in enumerate(runner.GROUPS):
            fid = f'fixture{i}'
            target = np.repeat(np.arange(1, 6, dtype=np.uint8), 8)[:, None].repeat(48, axis=1)
            target[0, 0] = 255
            name = f'targets/{fid}.png'
            Image.fromarray(target).save(self.run / name)
            targets.append({'frame': fid, 'file': name, 'sha256': sha256(self.run / name)})
            rgb = np.full((40, 48, 3), 60 + i, np.uint8)
            raw = self.root / f'{fid}.png'; Image.fromarray(rgb).save(raw)
            frames.append({'id': fid, 'file_name': raw.name, 'rgb': raw.name, 'image_id': i + 1,
                'width': 48, 'height': 40, 'sequence': f'clip{i}', 'scene_type': group, 'review_status': 'pending'})
            for branch in runner.BRANCHES:
                name = f'inputs/{fid}__{branch}.png'; Image.fromarray(rgb).save(self.run / name)
                images.append({'frame': fid, 'branch': branch, 'file': name, 'sha256': sha256(self.run / name),
                    'preprocessing_seconds': 0., 'origin': 'fresh'})
        write_json(self.run / 'gt_conversion.json', {'status': 'synthetic_only'})
        self.record = {'status': 'images_ready', 'signature': 'synthetic_only', 'smoke': True,
            'public_directory': 'outputs/mutual/self_collected57_smoke',
            'selection': {'count': 2, 'frames': frames}, 'config': config,
            'settings': read_json(ROOT / runner.CONFIG), 'device': 'cpu', 'sam_provenance': {'fixture': 'no-real-model'},
            'model': None, 'protected_sha256': {}, 'images': images, 'pairs': [], 'targets': targets,
            'gt_conversion_sha256': sha256(self.run / 'gt_conversion.json'), 'branches': list(runner.BRANCHES),
            'expected_images': 14, 'expected_predictions': 70, 'separation': [],
            'environment': {'fixture': 'synthetic_only'}, 'timing_policy': 'synthetic_only'}
        write_json(self.run / 'summary.json', self.record)
        FakeSAM.calls = []; FakeSAM.fail_at = None

    def infer(self):
        with patch.object(runner, 'Sam3Segmenter', FakeSAM), patch.object(runner, '_cleanup'), \
                patch.object(runner, 'postprocess_chunks', side_effect=lambda p, out, h, w, cfg: iter([out])):
            return runner.run_inference(self.root, self.run, self.root / 'unused-model')

    def test_five_class_task_is_opt_in_and_does_not_change_acdc_defaults(self):
        baseline_before = (ROOT / 'configs/baseline.json').read_bytes()
        task = runner.five_class_config(ROOT)
        with patch.object(runner, 'Sam3Segmenter', FakeSAM):
            model = runner.load_segmenter(self.root / 'unused', task, 'cpu')
        self.assertEqual(model.config['prompts'], TREE_PROMPTS)
        self.assertEqual(model.details['task_prompts'], TREE_PROMPTS)
        self.assertEqual(PROMPTS, ['car', 'building', 'traffic light', 'sign'])
        self.assertEqual(read_json(ROOT / 'configs/baseline.json')['label_schema'], LABEL_SCHEMA)
        self.assertEqual((ROOT / 'configs/baseline.json').read_bytes(), baseline_before)

    def test_all_70_queries_tree_group_scores_and_zero_new_call_replay(self):
        self.infer()
        self.assertEqual(len(FakeSAM.calls), 70)
        self.assertEqual(FakeSAM.calls.count('tree'), 14)
        metrics = runner.evaluate_run(self.root, self.run)
        self.assertEqual(metrics['coverage']['predictions'], 70)
        self.assertEqual(set(metrics['results']), {*runner.GROUPS, 'all57_supplementary'})
        self.assertEqual(len(metrics['per_image']), 14)
        self.assertEqual(len(metrics['per_class']), 105)
        for group in metrics['results']:
            for score in metrics['results'][group].values():
                self.assertAlmostEqual(score['per_class']['tree']['IoU'], .5)
                self.assertAlmostEqual(score['mIoU'], .9)
                self.assertEqual(score['classes_with_union'], 5)
        self.assertEqual([r['ignored_pixels'] for r in metrics['ground_truth_support']], [1, 1])
        for branch in runner.BRANCHES:
            groups = [np.asarray(metrics['results'][g][branch]['confusion_matrix']) for g in runner.GROUPS]
            np.testing.assert_array_equal(sum(groups), metrics['results']['all57_supplementary'][branch]['confusion_matrix'])
        before = (self.run / 'metrics.json').read_bytes()
        self.infer(); runner.evaluate_run(self.root, self.run)
        self.assertEqual(len(FakeSAM.calls), 70)
        self.assertEqual((self.run / 'metrics.json').read_bytes(), before)

    def test_interrupted_prompt_run_resumes_without_repeating_finished_queries(self):
        FakeSAM.fail_at = 3
        with self.assertRaises(KeyboardInterrupt):
            self.infer()
        saved = read_json(self.run / 'summary.json')
        self.assertEqual(saved['status'], 'inference_interrupted')
        self.assertEqual(len(saved['pairs']), 3)
        FakeSAM.fail_at = None
        self.infer()
        self.assertEqual(len(FakeSAM.calls), 70)
        runner.validate_coverage(read_json(self.run / 'summary.json'))

    def test_missing_tree_duplicates_and_prompt_mismatch_are_rejected(self):
        self.infer()
        record = read_json(self.run / 'summary.json')
        missing = copy.deepcopy(record)
        missing['pairs'] = [p for p in missing['pairs'] if p['category_id'] != 5]
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            runner.validate_coverage(missing)
        record['pairs'].append(record['pairs'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            runner.validate_coverage(record)
        record['pairs'].pop(); record['pairs'][0]['prompt'] = 'tree'
        with self.assertRaisesRegex(ValueError, 'prompt/category'):
            runner.validate_coverage(record)

    def test_partial_run_cannot_export_full_scores(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            runner.evaluate_run(self.root, self.run)
        self.assertFalse((self.run.parent / 'metrics.json').exists())

    def test_corrupted_input_and_target_cannot_resume(self):
        for key in ('images', 'targets'):
            path = self.run / self.record[key][0]['file']; original = path.read_bytes()
            path.write_bytes(original + b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.infer()
            path.write_bytes(original)
        self.assertEqual(FakeSAM.calls, [])

    def test_scoring_replay_detects_edited_confusion_counts(self):
        self.infer(); runner.evaluate_run(self.root, self.run)
        receipt = next((self.run / 'semantic').glob('*.json'))
        values = read_json(receipt); values['confusion_matrix'][0][0] += 1; write_json(receipt, values)
        with self.assertRaisesRegex(ValueError, 'confusion counts'):
            runner.evaluate_run(self.root, self.run)

    def test_smoke_membership_is_fixed_one_frame_per_group(self):
        selection = self.record['selection']
        smoke = runner.selected_frames(selection, True)
        self.assertEqual([f['scene_type'] for f in smoke['frames']], list(runner.GROUPS))
        self.assertEqual(runner.selected_frames(selection, False), selection)

    def test_seven_method_preparation_preserves_grid_and_replays_without_models(self):
        class Enhancement:
            created = 0
            released = 0
            def __init__(self, *args):
                Enhancement.created += 1
                self.details = {'fixture': 'synthetic_only'}
            def enhance(self, rgb):
                return np.clip(rgb + np.float32(.02), 0, 1), {'fixture': 'synthetic_only'}
            def release(self):
                Enhancement.released += 1
        record = copy.deepcopy(self.record)
        record.update(images=[], slot_settings={}, ai_settings={}, slot_model=None, ai_model=None,
            exposure_settings=read_json(ROOT / 'yun_tong/configs/classical_pilot.json'),
            reflection_settings=read_json(ROOT / 'gary/configs/li_brown_pilot.json'))
        write_json(self.run / 'summary.json', record)
        with patch.object(runner, 'ExposureSlot', Enhancement), patch.object(runner, 'ReflectionAI', Enhancement), \
                patch.object(runner, 'backend_check', return_value={'fixture': 'synthetic_only'}), \
                patch.object(runner, 'ai_backend_check', return_value={'fixture': 'synthetic_only'}), \
                patch.object(runner, '_cleanup'):
            prepared = runner.prepare_images(self.root, self.run)
            self.assertEqual(len(prepared['images']), 14)
            self.assertEqual(Enhancement.created, 2)
            self.assertEqual(Enhancement.released, 2)
            for row in prepared['images']:
                with Image.open(self.run / row['file']) as im:
                    self.assertEqual(im.size, (48, 40))
                    self.assertEqual(im.mode, 'RGB')
                if row['branch'] == 'original':
                    self.assertEqual(sha256(self.run / row['file']), sha256(self.root / (row['frame'] + '.png')))
            runner.prepare_images(self.root, self.run)
            self.assertEqual(Enhancement.created, 2)

    def test_prediction_hash_change_is_rejected_before_resume(self):
        self.infer()
        pair = read_json(self.run / 'summary.json')['pairs'][-1]
        with (self.run / pair['mask_file']).open('ab') as stream:
            stream.write(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'provenance changed'):
            self.infer()
        self.assertEqual(len(FakeSAM.calls), 70)


if __name__ == '__main__':
    unittest.main()
