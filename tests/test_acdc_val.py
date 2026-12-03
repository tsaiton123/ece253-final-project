"""Held-aside membership, frozen protocol, four-prompt execution and score replay."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

import mutual.acdc_val as runner
import mutual.acdc_train400 as engine
from sam3_baseline.common import read_json, write_json, sha256
from tests.test_self_collected57 import FakeSAM

ROOT = Path(__file__).resolve().parents[1]


def manifest():
    rows = []
    for seq, count in runner.EXPECTED_SEQUENCES.items():
        for i in range(count):
            fid = f'{seq}_frame_{i:06}'
            rows.append({'id': fid, 'split': 'val', 'sequence': seq, 'width': 1920, 'height': 1080,
                'rgb': f'rgb_anon/night/val/{seq}/{fid}_rgb_anon.png',
                'labelTrainIds': f'gt/night/val/{seq}/{fid}_gt_labelTrainIds.png'})
    return {'status': 'ready', 'condition': 'night', 'images': rows + [{'id': 'train_only', 'split': 'train'}]}


class ValSelectionTests(unittest.TestCase):
    def test_all106_membership_and_train_exclusion(self):
        m = manifest(); expected = runner.val_rows(m)
        m['images'].reverse()
        self.assertEqual(runner.val_rows(m), expected)
        self.assertEqual(len(expected), 106)

    def test_reject_duplicate_missing_wrong_sequence_or_train_path(self):
        for change in ('duplicate', 'missing', 'sequence', 'train_path', 'wrong_gt', 'train_id'):
            m = manifest()
            if change == 'duplicate': m['images'][1] = m['images'][0]
            if change == 'missing': m['images'].pop(0)
            if change == 'sequence': m['images'][0]['sequence'] = 'wrong'
            if change == 'train_path': m['images'][0]['rgb'] = m['images'][0]['rgb'].replace('/val/', '/train/')
            if change == 'wrong_gt': m['images'][0]['labelTrainIds'] = m['images'][1]['labelTrainIds']
            if change == 'train_id': m['images'][-1]['id'] = m['images'][0]['id']
            with self.subTest(change=change), self.assertRaises(ValueError): runner.val_rows(m)

    def test_frozen_protocol_rejects_config_drift_before_models(self):
        settings = runner.verify_protocol(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in settings['development_frozen_sha256']:
                p = root / path; p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes((ROOT / path).read_bytes())
            (root / runner.CONFIG).parent.mkdir(parents=True, exist_ok=True)
            write_json(root / runner.CONFIG, settings)
            runner.verify_protocol(root)
            config = root / settings['baseline_config']
            altered = read_json(config); altered['display_threshold'] = .6
            write_json(config, altered)
            with self.assertRaisesRegex(ValueError, 'do not tune'): runner.verify_protocol(root)

    def test_frozen_selection_works_without_receipt_rejects_gt_and_train_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (1920,1080)).save(root/'rgb.png')
            Image.new('L', (1920,1080), 13).save(root/'gt.png')
            settings={'selection':'selection.json','source_manifest':'missing.json','train_selection':'train.json'}
            train={'frames':[{'id':'train_only','rgb_sha256':'unrelated'}]};write_json(root/'train.json',train)
            frames=[]
            for row in runner.val_rows(manifest()):
                f={k:row[k] for k in ('id','split','sequence','width','height')}
                for key,source in [('rgb','rgb.png'),('labelTrainIds','gt.png')]:
                    f[key]='data/external/acdc/'+row[key];target=root/f[key];target.parent.mkdir(parents=True,exist_ok=True)
                    os.link(root/source,target);f[key+'_sha256']=sha256(target)
                frames.append(f)
            frozen={'dataset':'ACDC','condition':'night','split':'val','count':106,'frames':frames}
            write_json(root/'selection.json',frozen)
            with patch.object(runner,'verify_protocol',return_value=settings):
                self.assertEqual(runner.freeze_selection(root),frozen)
                train['frames'][0]['rgb_sha256']=frames[0]['rgb_sha256'];write_json(root/'train.json',train)
                with self.assertRaisesRegex(ValueError,'Identical RGB'):runner.freeze_selection(root)
                train['frames'][0]['rgb_sha256']='unrelated';write_json(root/'train.json',train)
                frozen['frames'][0]['labelTrainIds_sha256']='0'*64;write_json(root/'selection.json',frozen)
                with self.assertRaisesRegex(ValueError,'differs from frozen'):runner.freeze_selection(root)


class ValExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.run=self.root/'outputs/mutual/acdc_val106_smoke/fixture'
        for folder in ('inputs','masks','semantic','figures'): (self.run/folder).mkdir(parents=True)
        config=read_json(ROOT/'configs/baseline.json');frames=[];images=[]
        for i in range(2):
            fid=f'val_fixture{i}';target=np.zeros((40,48),np.uint8)
            for c,trainid in runner.TRAIN_IDS.items():target[(c-1)*8:c*8]=trainid
            target[0,0]=255
            gt=self.root/f'{fid}_gt.png';Image.fromarray(target).save(gt)
            raw=self.root/f'{fid}.png';Image.new('RGB',(48,40),(25,25,25)).save(raw)
            frames.append({'id':fid,'split':'val','sequence':f'seq{i}','width':48,'height':40,
                'rgb':raw.name,'rgb_sha256':sha256(raw),'labelTrainIds':gt.name,'labelTrainIds_sha256':sha256(gt)})
            for branch in runner.BRANCHES:
                p=self.run/'inputs'/f'{fid}__{branch}.png';p.write_bytes(raw.read_bytes())
                images.append({'frame':fid,'branch':branch,'file':p.relative_to(self.run).as_posix(),
                    'sha256':sha256(p),'origin':'fresh','preprocessing_seconds':0.})
        selection={'count':2,'split':'val','frames':frames};write_json(self.root/'selection.json',selection)
        self.record={'status':'images_ready','signature':'synthetic','smoke':True,
            'public_directory':'outputs/mutual/acdc_val106_smoke','selection':selection,
            'settings':{'selection':'selection.json'},'config':config,'device':'cpu',
            'sam_provenance':{'fixture':'no-real-model'},'model':None,'protected_sha256':{},
            'branches':list(runner.BRANCHES),'images':images,'pairs':[],'separation':[],
            'expected_images':14,'expected_predictions':56,'timing_policy':'synthetic',
            'environment':{'fixture':'synthetic'},'validation_images_used':True,'test_images_used':False}
        write_json(self.run/'summary.json',self.record)
        FakeSAM.calls=[];FakeSAM.fail_at=None

    def infer(self):
        with patch.object(engine,'Sam3Segmenter',FakeSAM),patch.object(engine,'_cleanup'), \
                patch.object(engine,'postprocess_chunks',side_effect=lambda p,out,h,w,cfg:iter([out])):
            return runner.run_inference(self.root,self.run,self.root/'no-model')

    def test_56_four_prompt_queries_scoring_and_zero_call_replay(self):
        self.infer();self.assertEqual(len(FakeSAM.calls),56);self.assertNotIn('tree',FakeSAM.calls)
        m=runner.evaluate_run(self.root,self.run)
        self.assertEqual(m['scope'],'implementation_smoke_only')
        self.assertTrue(m['verification']['validation_used']);self.assertFalse(m['verification']['test_used'])
        self.assertEqual(m['coverage']['reused_predictions'],0)
        for score in m['results'].values():self.assertEqual(score['mIoU'],1.)
        self.infer();m2=runner.evaluate_run(self.root,self.run)
        self.assertEqual(m,m2);self.assertEqual(len(FakeSAM.calls),56)
        figures=runner.render_figures(self.root,self.run,m)
        self.assertEqual(len(figures['examples']),2)

    def test_interruption_resume_and_partial_score_rejection(self):
        FakeSAM.fail_at=3
        with self.assertRaises(KeyboardInterrupt):self.infer()
        with self.assertRaisesRegex(ValueError,'Incomplete coverage'):runner.evaluate_run(self.root,self.run)
        FakeSAM.fail_at=None;self.infer();self.assertEqual(len(FakeSAM.calls),56)

    def test_wrong_prompt_import_or_count_rejected(self):
        self.infer();r=read_json(self.run/'summary.json')
        for kind in ('prompt','origin','count'):
            changed=copy.deepcopy(r)
            if kind=='prompt':changed['pairs'][0]['prompt']='tree'
            if kind=='origin':changed['pairs'][0]['origin']='train20_cache'
            if kind=='count':changed['expected_predictions']=2968
            with self.subTest(kind=kind),self.assertRaises(ValueError):runner.validate_coverage(changed)

    def test_corrupt_receipt_and_prediction_rejected(self):
        self.infer();m=runner.evaluate_run(self.root,self.run)
        path=(self.run/m['semantic_files'][0]['file']).with_suffix('.json')
        receipt=read_json(path);receipt['confusion_matrix'][1][1]-=1;receipt['confusion_matrix'][1][0]+=1
        write_json(path,receipt)
        with self.assertRaisesRegex(ValueError,'disagree with semantic pixels'):runner.evaluate_run(self.root,self.run)
        r=read_json(self.run/'summary.json');(self.run/r['pairs'][0]['mask_file']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'Prediction changed'):runner.evaluate_run(self.root,self.run)


if __name__=='__main__':unittest.main()
