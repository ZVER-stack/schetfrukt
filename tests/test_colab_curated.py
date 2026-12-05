import csv,importlib.util,tempfile,unittest,zipfile
from pathlib import Path
from PIL import Image

SPEC=importlib.util.spec_from_file_location('curated',Path(__file__).resolve().parents[1]/'tools/colab_curated.py')
c=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(c)

class ColabDataTests(unittest.TestCase):
 def score(self,f1,mae):
  return {'macro_f1':f1,'count_mae':mae,'negative_false_positives':0,'classes':{n:{'f1':f1} for n in c.NAMES}}

 def test_does_not_replace_better_colleague_with_weaker_new_weights(self):
  scores={'baseline':self.score(.8,.4),'colleague':self.score(.9,.2),'best':self.score(.85,.3)}
  self.assertEqual(c.choose_checkpoint(scores),('colleague',False,'colleague'))
  scores['best']=self.score(.92,.15)
  self.assertEqual(c.choose_checkpoint(scores),('best',True,'colleague'))

 def test_class_regression_blocks_better_overall_score(self):
  scores={'baseline':self.score(.8,.4),'best':self.score(.9,.3)}
  scores['best']['classes']['pear']['f1']=.5
  self.assertEqual(c.choose_checkpoint(scores),('baseline',False,'baseline'))

 def test_ordinary_domain_regression_blocks_orchard_gain(self):
  scores={'baseline':self.score(.6,2.),'best':self.score(.9,1.)}
  scores['baseline']['by_source']={'regression':{'images':87,'macro_f1_present':.9,'count_mae':.2}}
  scores['best']['by_source']={'regression':{'images':87,'macro_f1_present':.7,'count_mae':.5}}
  self.assertEqual(c.choose_checkpoint(scores),('baseline',False,'baseline'))
  scores['best']['by_source']['regression']={'images':87,'macro_f1_present':.89,'count_mae':.25}
  self.assertEqual(c.choose_checkpoint(scores),('best',True,'baseline'))

 def test_source_guard_cannot_be_bypassed_by_missing_candidate_metrics(self):
  reference=self.score(.7,.5);reference['by_source']={'home':{'images':58,'macro_f1_present':.9,'count_mae':.1}}
  self.assertFalse(c.safe_score(self.score(.9,.1),reference))

 def test_threshold_search_keeps_feasible_model_when_unconstrained_best_is_unsafe(self):
  baseline={**self.score(.8,.4),'confidence':.45}
  unsafe={**self.score(.92,.2),'confidence':.25,'negative_false_positives':3}
  feasible={**self.score(.9,.25),'confidence':.45,'negative_false_positives':1}
  chosen=c.choose_threshold([unsafe,feasible],[baseline],baseline['macro_f1'])
  self.assertEqual(chosen,feasible)
  self.assertEqual(c.choose_checkpoint({'baseline':baseline,'best':chosen}),('best',True,'baseline'))

 def test_threshold_search_does_not_waive_class_guard(self):
  baseline={**self.score(.8,.4),'confidence':.45}
  unsafe={**self.score(.92,.2),'confidence':.25}
  unsafe['classes']['orange']['f1']=.5
  feasible={**self.score(.88,.3),'confidence':.4}
  self.assertEqual(c.choose_threshold([unsafe,feasible],[baseline],.8),feasible)

 def test_all_thresholds_unsafe_still_preserves_reference(self):
  baseline={**self.score(.8,.4),'confidence':.45}
  unsafe={**self.score(.9,.5),'confidence':.3}
  chosen=c.choose_threshold([unsafe],[baseline],.8)
  self.assertEqual(c.choose_checkpoint({'baseline':baseline,'best':chosen}),('baseline',False,'baseline'))

 def test_threshold_must_preserve_stronger_reference_as_well_as_main(self):
  baseline={**self.score(.8,.4),'confidence':.45}
  colleague={**self.score(.9,.2),'confidence':.4}
  too_many={**self.score(.94,.3),'confidence':.25}
  feasible={**self.score(.92,.15),'confidence':.5}
  chosen=c.choose_threshold([too_many,feasible],[baseline,colleague],.9)
  self.assertEqual(chosen,feasible)

 def test_labels_reject_invalid_values(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.txt'
   for row in ['0 nan .5 .2 .2','0.5 .5 .5 .2 .2','4 .5 .5 .2 .2','0 .1 .1 .9 .9','0 .5 .5 0 .2']:
    p.write_text(row)
    with self.assertRaises(ValueError,msg=row):c.labels(p)
   p.write_text('');self.assertEqual(c.labels(p),[])
   p.write_text('2 .5 .5 1 1\n');self.assertEqual(c.labels(p),[(2,.5,.5,1.,1.)])

 def test_archive_rejects_escape_before_extract(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'bad.zip'
   for member in ['../outside.txt','C:/outside.txt','..\\outside.txt']:
    with zipfile.ZipFile(p,'w') as z:z.writestr(member,'x')
    with self.assertRaises(ValueError):c.extract(p,Path(d)/'data')
   self.assertFalse((Path(d)/'outside.txt').exists())

 def test_plan_caps_tree_without_crossing_splits(self):
  rows=[]
  for i in range(12):rows.append(dict(output=f'images/train/{i}.jpg',split='train',source='apple76',split_group='one-tree',classes=[0]))
  for cl in range(4):
   rows.append(dict(output=f'images/train/m{cl}.jpg',split='train',source='legacy',split_group=f'm{cl}',classes=[cl]))
   rows.append(dict(output=f'images/val/v{cl}.jpg',split='val',source='regression',split_group=f'v{cl}',classes=[cl]))
  rows.append(dict(output='images/val/n.jpg',split='val',source='mixed',split_group='n',classes=[]))
  a=c.make_plan(rows,cap=2);b=c.make_plan(rows,cap=2)
  self.assertEqual(a,b);self.assertEqual(sum(r['source']=='apple76' for r in a['train']),2)
  self.assertTrue(all(r['split']=='train' for r in a['train']))
  self.assertTrue(all(r['split']=='val' for r in a['selection']))
  self.assertEqual(len([r for r in c.make_plan(rows,cap=0)['train'] if r['source']=='apple76']),12)

 def test_training_label_change_invalidates_resume_identity(self):
  plan={'train':[{'output':'x','label_sha256':'before'}],'weighted_train':['x'],'selection':[],'audit':[],'orchard_cap_per_tree':4}
  before=c.plan_fingerprint(plan)
  plan['train'][0]['label_sha256']='after'
  self.assertNotEqual(c.plan_fingerprint(plan),before)

 def test_audit_does_not_share_selection_tree(self):
  rows=[dict(output=f'images/train/{cl}.jpg',split='train',source='legacy',split_group=f't{cl}',classes=[cl]) for cl in range(4)]
  rows += [dict(output=f'images/val/{cl}.jpg',split='val',source='regression',split_group=f'v{cl}',classes=[cl]) for cl in range(4)]
  rows.append(dict(output='images/val/sibling.jpg',split='val',source='other',split_group='v0',classes=[0]))
  rows.append(dict(output='images/val/new.jpg',split='val',source='other',split_group='new-tree',classes=[0]))
  plan=c.make_plan(rows)
  self.assertFalse({r['split_group'] for r in plan['selection']}&{r['split_group'] for r in plan['audit']})
  self.assertEqual([r['output'] for r in plan['unused_validation_views']],['images/val/sibling.jpg'])

 def fixture(self,root,leak=False,missing=False):
  rows=[]
  for n,split in enumerate(['train','val']):
   ip=root/'images'/split/'a.jpg';ip.parent.mkdir(parents=True)
   Image.new('RGB',(16,16),(n*100,0,0)).save(ip)
   lp=root/'labels'/split/'a.txt';lp.parent.mkdir(parents=True)
   if not(missing and split=='train'):lp.write_text('0 .5 .5 .5 .5\n')
   rel=ip.relative_to(root).as_posix();(root/(split+'.txt')).write_text('./'+rel+'\n')
   rows.append(dict(output=rel,split=split,source='test',split_group='shared' if leak else split,pixel_sha256=split,sha256=c.sha(ip)))
  (root/'data.yaml').write_text('names: [apple, banana, pear, orange]\n')
  with (root/'manifest.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

 def test_manifest_detects_scene_leakage(self):
  with tempfile.TemporaryDirectory() as d:
   self.fixture(Path(d),leak=True)
   with self.assertRaisesRegex(ValueError,'leaks'):c.validate_dataset(Path(d))

 def test_missing_annotation_is_not_a_negative(self):
  with tempfile.TemporaryDirectory() as d:
   self.fixture(Path(d),missing=True)
   with self.assertRaises(FileNotFoundError):c.validate_dataset(Path(d))

 def test_modified_photo_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.fixture(root);(root/'images/train/a.jpg').write_bytes(b'changed')
   with self.assertRaisesRegex(ValueError,'modified'):c.validate_dataset(root)

 def test_valid_dataset_and_plan_require_all_classes(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);self.fixture(root);rows=c.validate_dataset(root)
   self.assertEqual(len(rows),2)
   with self.assertRaisesRegex(ValueError,'all classes'):c.make_plan(rows)

if __name__=='__main__':unittest.main()
