"""Own-photo adaptation from V3 with public replay and fixed grouped validation."""
import argparse,json,sys,shutil,hashlib
from pathlib import Path
from collections import Counter
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tools.colab_curated as curated

OWN_URL=curated.RELEASE+'/v0.3.5-own-reviewed/team-own-reviewed-v2.zip'
OWN_SHA='5fa7b4063fb8a4d886d6ce2d004735d7f6d4fba66fb8a9c17a47a83a47a171d5'

def prepare(root,public):
 root.mkdir(parents=True,exist_ok=True)
 curated.extract(curated.fetch(root/'own.zip',OWN_URL,OWN_SHA),root/'own')
 rows=json.loads((root/'own/manifest.json').read_text(encoding='utf-8'))
 assert len(rows)==276
 train_groups={r['group'] for r in rows if r['split']=='train'}
 val_groups={r['group'] for r in rows if r['split']=='val'}
 if train_groups&val_groups:raise ValueError('Own scene leakage')
 for r in rows:
  if curated.sha(root/'own'/r['output'])!=r['prepared_sha256'] or curated.sha(root/'own'/r['label'])!=r['label_sha256']:raise ValueError('Own file hash differs')
  curated.labels(root/'own'/r['label'])
 plan=json.loads((public/'plan.json').read_text());dataset=Path(plan['dataset'])
 replay=[]
 caps={'banana':100,'pear640':100,'apple76':40,'apple81':40}
 seen=Counter()
 for r in sorted(plan['train'],key=curated.order):
  source=r['source'];cap=caps.get(source,10000)
  if seen[source]>=cap:continue
  seen[source]+=1;replay.append(r)
 paths=[]
 for r in rows:
  if r['split']=='train':paths.extend([str((root/'own'/r['output']).resolve())]*2)
 for r in replay:paths.append(str((dataset/r['output']).resolve()))
 val=[str((root/'own'/r['output']).resolve()) for r in rows if r['split']=='val']
 (root/'train.txt').write_text('\n'.join(paths)+'\n');(root/'val.txt').write_text('\n'.join(val)+'\n')
 (root/'data.yaml').write_text(yaml.safe_dump({'path':str(root.resolve()),'train':str((root/'train.txt').resolve()),'val':str((root/'val.txt').resolve()),'names':list(curated.NAMES)}))
 info={'own_archive_sha256':OWN_SHA,'own_train':[r for r in rows if r['split']=='train'],'own_val':[r for r in rows if r['split']=='val'],'public_replay':replay,'public_plan_fingerprint':plan['fingerprint'],'own_repetition':2,'training_paths':len(paths),'warning':'Development adaptation split, not organizer test. Same physical fruit in different arrangements; raw photo counts do not certify distinct qualifying scenes.'}
 curated.write_json(root/'plan.json',info)
 print(json.dumps({'own_train':218,'own_val':58,'weighted_train':len(paths),'public_replay_sources':seen}),flush=True)
 return info

def train(root,public,run,epochs=20):
 import torch,ultralytics
 from ultralytics import YOLO
 if not torch.cuda.is_available():raise RuntimeError('GPU runtime required')
 if (run/'fit').exists():raise ValueError('Run already exists; preserve completed runs')
 info=prepare(root,public);run.mkdir(parents=True,exist_ok=True)
 seed=public/'weights/baseline.pt'
 if curated.sha(seed)!=curated.ASSETS['baseline'][1]:raise ValueError('Unexpected V3 seed')
 opts=dict(data=str(root/'data.yaml'),project=str(run),name='fit',epochs=epochs,patience=8,
  imgsz=640,batch=8,device='0',workers=2,optimizer='AdamW',lr0=.00015,lrf=.1,weight_decay=.0005,warmup_epochs=1,
  mosaic=.2,close_mosaic=4,mixup=0.,degrees=8,translate=.08,scale=.25,hsv_h=.012,hsv_s=.3,hsv_v=.35,
  fliplr=.5,flipud=0.,seed=20261205,deterministic=True,save=True,save_period=5,plots=True,cache=False,max_det=100)
 curated.write_json(run/'recipe.json',{'seed_sha256':curated.sha(seed),'own_archive_sha256':OWN_SHA,'plan_sha256':curated.sha(root/'plan.json'),'options':opts,'environment':{'torch':torch.__version__,'ultralytics':ultralytics.__version__,'python':sys.version,'gpu':torch.cuda.get_device_name(0)}})
 shutil.copy2(root/'plan.json',run/'plan.json');shutil.copy2(root/'own/summary.json',run/'own-summary.json')
 YOLO(str(seed)).train(**opts)
 for p in (run/'fit/weights').glob('*.pt'):
  if p.stat().st_size>30_000_000:raise ValueError('Unexpected checkpoint size')
 shutil.copy2(public/'weights/crop-refiner.pt',run/'fit/weights/crop-refiner.pt')
 curated.write_json(run/'training-complete.json',{'weights':{p.name:curated.sha(p) for p in (run/'fit/weights').glob('*.pt')}})
 print('OWN ADAPTATION COMPLETE',run,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','train']);p.add_argument('--root',type=Path,required=True);p.add_argument('--public',type=Path,required=True);p.add_argument('--run',type=Path);p.add_argument('--epochs',type=int,default=20);a=p.parse_args()
 if a.stage=='prepare':prepare(a.root,a.public)
 else:
  if not a.run:p.error('--run required')
  train(a.root,a.public,a.run,a.epochs)
