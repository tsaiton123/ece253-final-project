"""Train400 split isolation, cache compatibility and exact-coverage contracts."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from sam3_baseline.common import read_json, write_json, sha256
from mutual.acdc_train400 import (BRANCHES, CONFIG, train_rows, validate_coverage,
    cache_mismatches, model_matches, freeze_selection, local_run_from_pointer, import_pilot)


def manifest():
    rows=[]
    for s in range(5):
        for i in range(80):
            rows.append({'id':f's{s}_{i:03}', 'sequence':f's{s}', 'split':'train',
                'width':1920,'height':1080, 'rgb':f'rgb_anon/night/train/s{s}/f{i}.png',
                'labelTrainIds':f'gt/night/train/s{s}/f{i}.png'})
    rows.append({'id':'do_not_open_val','split':'val'})
    return {'status':'ready','condition':'night','images':rows}


def record():
    frames=[{'id':'a'},{'id':'b'}]
    return {'selection':{'frames':frames},
        'images':[{'frame':f['id'],'branch':b} for f in frames for b in BRANCHES],
        'pairs':[{'frame':f['id'],'branch':b,'category_id':c} for f in frames for b in BRANCHES for c in range(1,5)]}


class Train400Tests(unittest.TestCase):
    def test_frozen_400_images_work_without_downloader_receipt_and_reject_changed_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/CONFIG;config.parent.mkdir(parents=True)
            frozen_path=root/'mutual/configs/selection.json'
            frozen_path.parent.mkdir(parents=True,exist_ok=True)
            write_json(config,{'source_manifest':'data/external/acdc/missing-local-receipt.json',
                               'selection':'mutual/configs/selection.json'})
            Image.new('RGB',(1920,1080)).save(root/'image.png')
            Image.new('L',(1920,1080),13).save(root/'label.png')
            hashes={key:sha256(root/name) for key,name in [('rgb','image.png'),('labelTrainIds','label.png')]}
            frames=[]
            for row in train_rows(manifest()):
                frame={k:row[k] for k in ('id','split','sequence','width','height')}
                for key,name in [('rgb','image.png'),('labelTrainIds','label.png')]:
                    relative='data/external/acdc/'+row[key]
                    path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
                    os.link(root/name,path)
                    frame[key]=relative;frame[key+'_sha256']=hashes[key]
                frames.append(frame)
            frozen={'schema_version':1,'dataset':'ACDC','condition':'night','split':'train',
                    'count':400,'frames':frames,'source_manifest_sha256':'0'*64}
            write_json(frozen_path,frozen);before=frozen_path.read_bytes()
            self.assertEqual(freeze_selection(root),frozen)
            self.assertEqual(frozen_path.read_bytes(),before)
            frozen['frames'][0]['labelTrainIds_sha256']='1'*64;write_json(frozen_path,frozen)
            with self.assertRaisesRegex(ValueError,'Image/GT differs'):freeze_selection(root)

    def test_missing_teammate_run_is_optional_but_damaged_local_run_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();pointer=root/'pointer.json'
            self.assertIsNone(local_run_from_pointer(root,pointer))
            write_json(pointer,{'run_directory':'outputs/missing'})
            self.assertIsNone(local_run_from_pointer(root,pointer))
            (root/'outputs/missing').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'summary is missing'):local_run_from_pointer(root,pointer)
            write_json(root/'outputs/missing/summary.json',{'status':'initialized'})
            self.assertEqual(local_run_from_pointer(root,pointer),root/'outputs/missing')
            write_json(pointer,{'run_directory':'../outside'})
            with self.assertRaisesRegex(ValueError,'local outputs'):local_run_from_pointer(root,pointer)

    def test_pilot_import_without_transferred_raw_outputs_records_cache_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'outputs/new';run.mkdir(parents=True)
            write_json(root/'pilot.json',{'run_directory':'outputs/teammates-machine'})
            write_json(run/'summary.json',{'reuse_pilot':True,'settings':{'pilot_pointer':'pilot.json'}})
            imported=import_pilot(root,run)
            self.assertEqual(imported['pilot_cache']['status'],'unavailable_skipped')
            self.assertEqual(imported,read_json(run/'summary.json'))

    def test_processor_tuple_list_roundtrip_matches_but_changed_value_fails(self):
        live={'processor':{'image_mean':(.5,.5,.5)},'device':'mps'}
        saved={'processor':{'image_mean':[.5,.5,.5]},'device':'mps'}
        self.assertTrue(model_matches(live,saved))
        saved['processor']['image_mean'][0]=.4
        self.assertFalse(model_matches(live,saved))

    def test_full_train_membership_is_order_independent_and_excludes_val(self):
        m=manifest(); expected=train_rows(m)
        m['images'].reverse()
        self.assertEqual(train_rows(m),expected)
        self.assertEqual(len(expected),400)
        self.assertTrue(all(r['split']=='train' for r in expected))

    def test_duplicate_or_missing_train_frame_rejected(self):
        m=manifest(); m['images'][1]=m['images'][0]
        with self.assertRaisesRegex(ValueError,'400 unique'): train_rows(m)
        m=manifest(); m['images'].pop(0)
        with self.assertRaisesRegex(ValueError,'400 unique'): train_rows(m)

    def test_val_path_mislabeled_as_train_and_path_escape_rejected(self):
        for path in ['rgb_anon/night/val/s0/x.png','rgb_anon/night/train/../../../x.png','/tmp/x.png']:
            m=manifest();m['images'][0]['rgb']=path
            with self.assertRaisesRegex(ValueError,'source path'): train_rows(m)

    def test_partial_run_can_resume_but_cannot_export_full_score(self):
        r=record();r['pairs'].pop()
        validate_coverage(r,require_complete=False)
        with self.assertRaisesRegex(ValueError,'Incomplete coverage'): validate_coverage(r)
        validate_coverage(record())

    def test_duplicate_or_wrong_branch_cannot_fake_expected_count(self):
        r=record();r['pairs'][-1]=r['pairs'][0]
        with self.assertRaisesRegex(ValueError,'Duplicate'): validate_coverage(r)
        r=record();r['pairs'][-1]['branch']='unexpected'
        with self.assertRaisesRegex(ValueError,'unexpected'): validate_coverage(r)

    def test_prediction_requires_input_even_on_partial_resume(self):
        r=record();r['images'].pop()
        with self.assertRaisesRegex(ValueError,'prepared input'): validate_coverage(r,False)

    def test_cache_rejects_changed_parameters_model_backend_packages_or_gt(self):
        r={'config':{'threshold':.5},'exposure_settings':{'gamma':.85},
           'reflection_settings':{},'device':'mps','sam_provenance':{'revision':'pinned'},
           'environment':{'python':'3.12','platform':'mac','packages':{'torch':'pinned','einops':'extra'}},
           'selection':{'frames':[{'id':'f','rgb_sha256':'a','labelTrainIds_sha256':'b'}]}}
        p=copy.deepcopy(r);p['model']={'model_provenance':p.pop('sam_provenance')}
        del p['environment']['packages']['einops']
        self.assertEqual(cache_mismatches(r,p),[])
        for key,value in [('config',{}),('exposure_settings',{}),('device','cpu')]:
            changed=copy.deepcopy(p);changed[key]=value
            self.assertIn(key,cache_mismatches(r,changed))
        changed=copy.deepcopy(p);changed['model']['model_provenance']['revision']='other'
        self.assertIn('model_provenance',cache_mismatches(r,changed))
        changed=copy.deepcopy(p);changed['environment']['packages']['torch']='other'
        self.assertIn('package:torch',cache_mismatches(r,changed))
        changed=copy.deepcopy(p);changed['selection']['frames'][0]['labelTrainIds_sha256']='different'
        self.assertIn('input_or_GT:f',cache_mismatches(r,changed))



class SevenBranchTests(unittest.TestCase):
    def test_branches_match_config_and_have_labels(self):
        import mutual.acdc_train400 as runner
        root=Path(__file__).resolve().parents[1]
        self.assertEqual(read_json(root/CONFIG)['branches'], list(BRANCHES))
        self.assertEqual(len(BRANCHES), 7)
        self.assertEqual(BRANCHES[-1], 'reflection_ai')
        for table in (runner.TITLES, runner.LABELS, runner.COLORS):
            self.assertTrue(set(BRANCHES) <= set(table))
        self.assertIn('gary/reflection/ai.py', runner.IMPLEMENTATIONS)

    def test_unknown_branch_is_rejected_not_routed_to_a_model(self):
        import mutual.acdc_train400 as runner
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); run=root/'run'; (run/'inputs').mkdir(parents=True)
            Image.new('RGB',(4,4)).save(root/'img.png')
            write_json(run/'summary.json', {'protected_sha256':{}, 'images':[], 'pairs':[], 'separation':[],
                'device':'cpu', 'selection':{'count':1,'frames':[{'id':'f','rgb':'img.png'}]}})
            original=runner.BRANCHES
            runner.BRANCHES=('not_a_branch',)
            try:
                with self.assertRaisesRegex(ValueError,'Unknown branch'):
                    runner.prepare_images(root, run)
            finally:
                runner.BRANCHES=original
            self.assertEqual(read_json(run/'summary.json')['status'], 'preparation_interrupted')

if __name__=='__main__': unittest.main()
