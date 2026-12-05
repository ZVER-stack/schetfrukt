"""Balanced continuation after the green-orange audit failed. Never train on audit trees."""
import argparse,json,sys,shutil,hashlib
from pathlib import Path
from collections import Counter
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tools.colab_curated as c
from tools import colab_own
TAG='v0.3.6-orange-data'
ASSETS={
 'orange-reviewed-stage3.zip':'4eb304351835e357ccf8cdeee96d7438e46000b5051e7547599424ca3f934872',
 'own-adapted-seed.pt':'2755c4adc0b080ebf1344c325713e8dc0452b1afb4bdba1b1c52d360272e87a7',
 'own-negative-mining.json':'a483ee0e008b034ef240bb8459add0312fa3319896968a40dec9e32dc1fa4d30'}
def prepare(root,public,own_root):
 root.mkdir(parents=True,exist_ok=True)
 if not (public/'plan.json').is_file():c.prepare(argparse.Namespace(root=public,dataset=None,orchard_cap=4))
 public_plan=json.loads((public/'plan.json').read_text());assert public_plan['dataset_archive_sha256']==c.ASSETS['dataset'][1]
 colab_own.prepare(own_root,public)
 own=own_root/'own';own_rows=json.loads((own/'manifest.json').read_text(encoding='utf-8'))
 for name,digest in ASSETS.items():c.fetch(root/'downloads'/name,f'{c.RELEASE}/{TAG}/{name}',digest)
 c.extract(root/'downloads/orange-reviewed-stage3.zip',root/'orange');orange=root/'orange';orange_rows=json.loads((orange/'manifest.json').read_text(encoding='utf-8'))
 folds={s:{r['scene_group'] for r in orange_rows if r['role']==s} for s in ['train','val','audit']}
 assert all(not folds[a]&folds[b] for a,b in [('train','val'),('train','audit'),('val','audit')])
 for r in orange_rows:
  if c.sha(orange/r['output'])!=r['sha256'] or c.sha(orange/r['label'])!=r['label_sha256']:raise ValueError('Orange file changed')
  c.labels(orange/r['label'])
 mining=json.loads((root/'downloads/own-negative-mining.json').read_text());assert mining['training_only'] and mining['seed_sha256']==ASSETS['own-adapted-seed.pt']
 own_train={r['image']:r for r in own_rows if r['split']=='train'};hard={}
 for r in mining['records']:
  if r['image'] not in own_train or own_train[r['image']]['boxes'] or own_train[r['image']]['prepared_sha256']!=r['sha256']:raise ValueError('Negative mining is not own-training-only')
  hard[r['image']]=r['max_false_score']>=.4
 paths=[];validation=[];entries=[]
 for r in own_rows:
  if r['split']=='train':
   n=2 if r['boxes'] else (12 if hard.get(r['image']) else 4)
   paths.extend([str((own/r['output']).resolve())]*n);entries.append({'kind':'own','image':r['image'],'sha256':r['prepared_sha256'],'label_sha256':r['label_sha256'],'group':r['group'],'repeats':n})
  else:validation.append(str((own/r['output']).resolve()))
 for r in orange_rows:
  if r['role']=='train':
   paths.extend([str((orange/r['output']).resolve())]*6);entries.append({'kind':'orange','image':r['output'],'sha256':r['sha256'],'label_sha256':r['label_sha256'],'group':r['scene_group'],'repeats':6})
  elif r['role']=='val':validation.append(str((orange/r['output']).resolve()))
 dataset=Path(public_plan['dataset']);caps={'apple76':25,'apple81':25,'pear640':50,'banana':100};seen=Counter()
 for r in sorted(public_plan['train'],key=c.order):
  source=r['source']
  if seen[source]>=caps.get(source,10000):continue
  seen[source]+=1;n=3 if not r['classes'] else 1
  paths.extend([str((dataset/r['output']).resolve())]*n);entries.append({'kind':'public','image':r['output'],'sha256':r['sha256'],'label_sha256':r['label_sha256'],'group':r['split_group'],'repeats':n})
 (root/'train.txt').write_text('\n'.join(paths)+'\n');(root/'val.txt').write_text('\n'.join(validation)+'\n')
 (root/'data.yaml').write_text(yaml.safe_dump({'path':str(root.resolve()),'train':str((root/'train.txt').resolve()),'val':str((root/'val.txt').resolve()),'names':list(c.NAMES)}))
 identity={'entries':entries,'own_archive_sha256':colab_own.OWN_SHA,'orange_archive_sha256':ASSETS['orange-reviewed-stage3.zip'],'public_plan_fingerprint':public_plan['fingerprint'],'own_val':[r['prepared_sha256'] for r in own_rows if r['split']=='val'],'orange_val':[r['sha256'] for r in orange_rows if r['role']=='val']}
 fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
 plan={**identity,'fingerprint':fingerprint,'weighted_images':len(paths),'validation_images':len(validation),'public_replay_sources':seen,'held_out_orange_audit_scenes':sorted(folds['audit']),'warning':'Only own train and orange train enter training; own58 + orange34 development select checkpoints. Orange audit18 and organizer data are not used in training or selection. Own photo diversity minima remain uncertified; repetitions are optimization weights, not new photos.'}
 c.write_json(root/'plan.json',plan);print(json.dumps({k:plan[k] for k in ['fingerprint','weighted_images','validation_images','public_replay_sources']}),flush=True);return plan

def train(a):
 import torch,ultralytics
 from ultralytics import YOLO
 device=getattr(a,'device','0');threads=getattr(a,'threads',4)
 if device!='cpu' and not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime or explicitly use --device cpu')
 torch.set_num_threads(threads)
 plan=prepare(a.root,a.public,a.own);run=a.run
 seed=a.public/'weights/baseline.pt' if getattr(a,'seed','own')=='baseline' else a.root/'downloads/own-adapted-seed.pt'
 base_fingerprint=plan['fingerprint'];data=a.root/'data.yaml'
 if getattr(a,'robust',False):
  from tools.robust_train_views import build
  data,augmentation=build(a.root,plan,a.public,a.own)
  plan={**plan,'base_plan_fingerprint':base_fingerprint,'augmentation':augmentation,'fingerprint':augmentation['fingerprint']}
 if getattr(a,'resume',False):
  recipe=json.loads((run/'recipe.json').read_text())
  if recipe['plan_fingerprint']!=plan['fingerprint']:raise ValueError('Resume data or split changed')
  if recipe['seed_sha256']!=c.sha(seed):raise ValueError('Resume seed differs')
  if (run/'training-complete.json').is_file():print('Training already complete; evaluate the preserved run.',flush=True);return
  checkpoint=run/'fit/weights/last.pt'
  if not checkpoint.is_file():raise ValueError('No saved last.pt to resume')
  events=run/'resume-events.json';history=json.loads(events.read_text()) if events.exists() else []
  history.append({'checkpoint_sha256':c.sha(checkpoint),'device':device,'python':sys.version,'torch':torch.__version__,'ultralytics':ultralytics.__version__});c.write_json(events,history)
  YOLO(str(checkpoint)).train(resume=True,device=device,workers=0 if device=='cpu' else 2)
  c.write_json(run/'training-complete.json',{'weights':{p.name:c.sha(p) for p in (run/'fit/weights').glob('*.pt')}});print('BALANCED ORANGE RESUME COMPLETE',run,flush=True);return
 if (run/'fit').exists():raise ValueError('Choose a new run directory; preserve previous results')
 run.mkdir(parents=True,exist_ok=True)
 options=dict(data=str(data),project=str(run),name='fit',epochs=a.epochs,patience=8,imgsz=getattr(a,'size',640),batch=8,device=device,workers=2,freeze=getattr(a,'freeze',None),
  optimizer='AdamW',lr0=getattr(a,'lr',.0001),lrf=.1,weight_decay=.0005,warmup_epochs=1,mosaic=.35,close_mosaic=4,mixup=0.,degrees=8,translate=.08,scale=.3,
  hsv_h=.012,hsv_s=.35,hsv_v=.4,fliplr=.5,flipud=0.,seed=20261205,deterministic=True,save=True,save_period=5,plots=True,cache=False,max_det=100)
 c.write_json(run/'recipe.json',{'seed_sha256':c.sha(seed),'plan_fingerprint':plan['fingerprint'],'options':options,'environment':{'python':sys.version,'torch':torch.__version__,'ultralytics':ultralytics.__version__,'device':device,'threads':threads,'gpu':torch.cuda.get_device_name(0) if device!='cpu' else None}})
 c.write_json(run/'plan.json',plan);YOLO(str(seed)).train(**options)
 c.write_json(run/'training-complete.json',{'weights':{p.name:c.sha(p) for p in (run/'fit/weights').glob('*.pt')}});print('BALANCED ORANGE TRAINING COMPLETE',run,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','train']);p.add_argument('--root',type=Path,required=True);p.add_argument('--public',type=Path,required=True);p.add_argument('--own',type=Path,required=True);p.add_argument('--run',type=Path);p.add_argument('--epochs',type=int,default=20);p.add_argument('--device',default='0');p.add_argument('--threads',type=int,default=4);p.add_argument('--freeze',type=int);p.add_argument('--size',type=int,default=640);p.add_argument('--resume',action='store_true')
 p.add_argument('--seed',choices=['own','baseline'],default='own');p.add_argument('--lr',type=float,default=.0001);p.add_argument('--robust',action='store_true');a=p.parse_args()
 if a.stage=='prepare':prepare(a.root,a.public,a.own)
 else:
  if not a.run:p.error('--run required')
  train(a)
