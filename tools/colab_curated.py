"""Curated Colab continuation with frozen splits, durable runs and service evaluation."""
import argparse, csv, hashlib, json, math, shutil, sys
from collections import Counter
from dataclasses import replace
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED
import requests
import yaml

REPO_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO_ROOT))
NAMES=('apple','banana','pear','orange')
RELEASE='https://github.com/ZVER-stack/schetfrukt/releases/download'
ASSETS={
 'dataset':(f'{RELEASE}/v0.3.4-colab-ready/fruit-training-data-v1.zip','a802937335ed4827290ba236990a42db45d4b44fb85809654e8b3128e3219729'),
 'baseline':(f'{RELEASE}/v0.3.1-lookalikes/fruit-detector-v2.pt','b2c720c7452e4131b60f088743f5d41aaade129640b35aa7eb3a5988cc2f2525'),
 'refiner':(f'{RELEASE}/v0.3.1-lookalikes/crop-refiner.pt','33cf87ef77f238feb6d3273f209ebf4f57f14164ae01aa629680db0c176b76da'),
 'colleague':('https://raw.githubusercontent.com/ZVER-stack/schetfrukt/93efde2a767aefe66ed80421312c9d38fbbbdf25/weights/public-fruit.pt','5c33729669d711553d507f2b3318c968c9b28b1d5b2747d3888d844cc2476a4d'),
}

def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix(path.suffix+'.partial')
 temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(path)

def fetch(path,url,expected):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.is_file() and sha(path)==expected:return path
 temp=path.with_suffix(path.suffix+'.partial')
 with requests.get(url,stream=True,timeout=(30,180)) as r:
  r.raise_for_status()
  with temp.open('wb') as f:
   for block in r.iter_content(4*1024*1024):f.write(block)
 if sha(temp)!=expected:raise ValueError('Download checksum mismatch: '+path.name)
 temp.replace(path);print('Verified download:',path.name,flush=True);return path

def extract(archive,destination):
 destination=Path(destination).resolve()
 with ZipFile(archive) as z:
  for info in z.infolist():
   name=PurePosixPath(info.filename)
   if name.is_absolute() or '..' in name.parts or ':' in info.filename or '\\' in info.filename:
    raise ValueError('Unsafe archive member')
   if not (destination/info.filename).resolve().is_relative_to(destination):raise ValueError('Unsafe archive target')
   if (info.external_attr>>16)&0o170000==0o120000:raise ValueError('Archive symlink forbidden')
  z.extractall(destination)

def labels(path):
 result=[]
 for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
  if not line.strip():continue
  v=list(map(float,line.split()))
  if len(v)!=5 or not all(math.isfinite(x) for x in v):raise ValueError('Non-finite/malformed label')
  c,x,y,w,h=v
  if c!=int(c) or not 0<=c<4 or not (w>0 and h>0 and min(x-w/2,y-h/2)>=-1e-6 and max(x+w/2,y+h/2)<=1+1e-6):raise ValueError('Invalid label geometry/class')
  result.append((int(c),x,y,w,h))
 return result

def order(row):return hashlib.sha256(row['output'].encode()).hexdigest()

def validate_dataset(dataset):
 dataset=Path(dataset).resolve()
 spec=yaml.safe_load((dataset/'data.yaml').read_text(encoding='utf-8-sig'))
 if tuple(spec['names'])!=NAMES:raise ValueError('Unexpected class order')
 with (dataset/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 groups={};pixels={};seen=set()
 for r in rows:
  rel=PurePosixPath(r['output'])
  if rel.is_absolute() or '..' in rel.parts or rel.parts[:2]!=('images',r['split']) or r['split'] not in {'train','val'}:raise ValueError('Invalid manifest path/split')
  if r['output'] in seen:raise ValueError('Duplicate manifest image')
  seen.add(r['output']);ip=dataset/r['output']
  if not ip.resolve().is_relative_to(dataset) or sha(ip)!=r['sha256']:raise ValueError('Missing/modified image: '+str(ip))
  lp=dataset/'labels'/r['split']/(ip.stem+'.txt');r['label']=lp.relative_to(dataset).as_posix()
  parsed=labels(lp);r['label_sha256']=sha(lp);r['classes']=sorted({b[0] for b in parsed});r['box_counts']=dict(Counter(str(b[0]) for b in parsed))
  for key,table in [('split_group',groups),('pixel_sha256',pixels)]:
   token=r[key]
   if token in table and table[token]!=r['split']:raise ValueError(key+' leaks across train/val')
   table[token]=r['split']
  if len(parsed)>100:raise ValueError('Service max_det limit exceeded')
 for split in ['train','val']:
  listed={line.strip().removeprefix('./') for line in (dataset/(split+'.txt')).read_text().splitlines() if line.strip()}
  if listed!={r['output'] for r in rows if r['split']==split}:raise ValueError('Split list differs from manifest')
 return rows

def make_plan(rows,cap=4):
 """Select training views per tree and keep a separate public audit partition."""
 train=[];trees=Counter()
 for r in sorted((r for r in rows if r['split']=='train'),key=order):
  if r['source'] in {'apple76','apple81','pear640'} and cap:
   if trees[r['split_group']]>=cap:continue
   trees[r['split_group']]+=1
  train.append(r)
 val=[r for r in rows if r['split']=='val'];selected=set()
 for r in val:
  if r['source'] in {'regression','lvis','mixed'} or not r['classes']:selected.add(r['output'])
 for source,limit in [('apple76',40),('apple81',40),('pear640',50),('banana',60)]:
  selected.update(r['output'] for r in sorted((r for r in val if r['source']==source),key=order)[:limit])
 selection=[r for r in val if r['output'] in selected]
 selected_groups={r['split_group'] for r in selection}
 audit=[r for r in val if r['split_group'] not in selected_groups]
 unused=[r for r in val if r['output'] not in selected and r['split_group'] in selected_groups]
 if {c for r in selection for c in r['classes']}!=set(range(4)):raise ValueError('Selection set must contain all classes')
 freq=Counter(c for r in train for c in r['classes']);largest=max(freq.values())
 weighted=[]
 for r in train:
  repeat=max([1]+[min(6,max(1,round(math.sqrt(largest/freq[c])))) for c in r['classes']])
  if not r['classes']:repeat=3
  weighted.extend([r['output']]*repeat)
 return {'train':train,'weighted_train':weighted,'selection':selection,'audit':audit,'unused_validation_views':unused,'orchard_cap_per_tree':cap,
         'warning':'Public development selection. Remaining public audit is not organizer test; legacy data were used before. Own team images are not paired and are excluded.'}

def plan_fingerprint(plan):
 identity={k:plan[k] for k in ['train','weighted_train','selection','audit','orchard_cap_per_tree']}
 return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()

def prepare(args):
 root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
 if args.dataset:dataset=args.dataset.resolve()
 else:
  archive=fetch(root/'downloads/fruit-training-data-v1.zip',*ASSETS['dataset'])
  dataset=root/'dataset';stamp=dataset/'.source-sha256'
  if not stamp.exists() or stamp.read_text()!=ASSETS['dataset'][1]:
   if dataset.exists():raise ValueError('Existing dataset has another provenance; choose a fresh root')
   extract(archive,dataset);stamp.write_text(ASSETS['dataset'][1])
 rows=validate_dataset(dataset);plan=make_plan(rows,args.orchard_cap)
 for key in ['baseline','refiner','colleague']:
  name={'baseline':'baseline.pt','refiner':'crop-refiner.pt','colleague':'colleague.pt'}[key]
  fetch(root/'weights'/name,*ASSETS[key])
 plan_dir=root/'plan';plan_dir.mkdir(exist_ok=True)
 for name,items in [('train',plan['weighted_train']),('selection',[r['output'] for r in plan['selection']]),('audit',[r['output'] for r in plan['audit']])]:
  (plan_dir/(name+'.txt')).write_text(''.join((dataset/p).as_posix()+'\n' for p in items))
 spec={'path':str(dataset),'train':str(plan_dir/'train.txt'),'val':str(plan_dir/'selection.txt'),'names':list(NAMES)}
 (plan_dir/'data.yaml').write_text(yaml.safe_dump(spec,sort_keys=False),encoding='utf-8')
 plan['dataset']=str(dataset);plan['dataset_archive_sha256']=ASSETS['dataset'][1]
 plan['fingerprint']=plan_fingerprint(plan)
 write_json(root/'plan.json',plan)
 counts={s:len(plan[s]) for s in ['train','selection','audit']};counts['weighted_train']=len(plan['weighted_train'])
 print(json.dumps({'plan':counts,'fingerprint':plan['fingerprint']},indent=2),flush=True)

def service_settings():
 from core import Settings
 return Settings(confidence=.45,image_size=640,refiner=True,refiner_sha256=ASSETS['refiner'][1],
                 refiner_reject=.9,refiner_relabel=1.,refiner_classes=('apple',))

def predict(weights,entries,dataset,device,size,settings=None):
 from core import Detector
 from PIL import Image
 detector=Detector(weights,replace(settings or service_settings(),image_size=size),device=device)
 records=[]
 for n,r in enumerate(entries):
  with Image.open(dataset/r['output']) as im:
   image=im.convert('RGB');w,h=image.size
  truth=[{'class':NAMES[c],'xyxy':[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]} for c,x,y,bw,bh in labels(dataset/r['label'])]
  boxes,ms=detector.predict(image,full_scores=True)
  records.append({'image':r['output'],'source':r['source'],'width':w,'height':h,'truth':truth,'boxes':boxes,'inference_ms':ms})
  if n%100==0:print('Evaluation:',Path(weights).name,n,'/',len(entries),flush=True)
 del detector
 return records

def summarize(records,threshold):
 from metrics import working_metrics,coco_metrics
 result={**working_metrics(records,threshold),**coco_metrics(records)}
 result['classes_present']=[c for c in NAMES if result['classes'][c]['gt']]
 result['macro_f1_present']=sum(result['classes'][c]['f1'] for c in result['classes_present'])/len(result['classes_present']) if result['classes_present'] else None
 result['images']=len(records);result['mean_inference_ms']=sum(r['inference_ms'] for r in records)/len(records)
 result['negative_false_positives']=sum(sum(b['confidence']>=threshold for b in r['boxes']) for r in records if not r['truth'])
 result['by_source']={}
 for source in sorted({r['source'] for r in records}):
  subset=[r for r in records if r['source']==source];m=working_metrics(subset,threshold)
  active=[v['f1'] for v in m['classes'].values() if v['gt']]
  m['macro_f1_present']=sum(active)/len(active) if active else None
  result['by_source'][source]={'images':len(subset),**m}
 return result

def safe_score(score,reference):
 return (all(score['classes'][c]['f1']>=reference['classes'][c]['f1']-.04 for c in NAMES)
         and score['count_mae']<=reference['count_mae']
         and score['negative_false_positives']<=reference['negative_false_positives']+1
         and safe_sources(score,reference))


def source_scores(records,threshold):
 from metrics import working_metrics
 result={}
 for source in sorted({r['source'] for r in records}):
  subset=[r for r in records if r['source']==source];m=working_metrics(subset,threshold)
  active=[v['f1'] for v in m['classes'].values() if v['gt']]
  result[source]={'images':len(subset),**m,'macro_f1_present':sum(active)/len(active) if active else None}
 return result


def safe_sources(score,reference):
 # An orchard improvement must not hide an ordinary-scene regression.
 for source,r in reference.get('by_source',{}).items():
  if r['images']<20 or r['macro_f1_present'] is None:continue
  s=score.get('by_source',{}).get(source)
  if s is None or s['macro_f1_present'] is None:return False
  if s['macro_f1_present']<r['macro_f1_present']-.04 or s['count_mae']>r['count_mae']+.1:return False
 return True


def threshold_curve(records):
 from metrics import working_metrics
 candidates=[]
 for x in range(25,71,5):
  score=working_metrics(records,x/100)
  score['negative_false_positives']=sum(sum(b['confidence']>=x/100 for b in r['boxes']) for r in records if not r['truth'])
  score['by_source']=source_scores(records,x/100)
  candidates.append(score)
 return candidates


def choose_threshold(candidates,references=(),minimum_f1=0.):
 # Search the feasible operating points before rejecting the entire checkpoint.
 eligible=[s for s in candidates if s['macro_f1']>=minimum_f1 and all(safe_score(s,r) for r in references)]
 return max(eligible or candidates,key=lambda s:(s['macro_f1'],-s['count_mae'],-s['negative_false_positives'],s['confidence']))


def score_selection(records):
 best=choose_threshold(threshold_curve(records))
 return summarize(records,best['confidence'])

def choose_checkpoint(scores):
 """Keep the strongest accepted starting model when training does not beat it."""
 baseline=scores['baseline']
 references=['baseline']
 if 'colleague' in scores and scores['colleague']['macro_f1']>=baseline['macro_f1'] and safe_score(scores['colleague'],baseline):references.append('colleague')
 rank=lambda n:(scores[n]['macro_f1'],-scores[n]['count_mae'])
 reference=max(references,key=rank)
 eligible=[n for n,s in scores.items() if n not in {'baseline','colleague'}
           and s['macro_f1']>scores[reference]['macro_f1'] and safe_score(s,baseline) and safe_score(s,scores[reference])]
 return (max(eligible,key=rank) if eligible else reference),bool(eligible),reference

def train(args):
 import torch
 from ultralytics import YOLO
 if args.device!='cpu' and not torch.cuda.is_available():raise RuntimeError('Select a Colab GPU runtime')
 torch.set_num_threads(2 if args.device!='cpu' else 6)
 root=args.root.resolve();run=args.run.resolve();plan=json.loads((root/'plan.json').read_text());run.mkdir(parents=True,exist_ok=True)
 checkpoint=run/'fit/weights/last.pt'
 if args.resume:
  recipe=json.loads((run/'recipe.json').read_text())
  if recipe['plan_fingerprint']!=plan['fingerprint']:raise ValueError('Resume data/selection changed')
  if not checkpoint.is_file():raise ValueError('No last.pt to resume')
  if (run/'training-complete.json').exists():print('Training already complete; run select.',flush=True);return
  YOLO(str(checkpoint)).train(resume=True,device=args.device,workers=0 if args.device=='cpu' else 2)
 else:
  if (run/'fit').exists():raise ValueError('Run exists. Use --resume or a new run name.')
  seed=root/'weights'/('colleague.pt' if args.seed=='colleague' else 'baseline.pt')
  options=dict(data=str(root/'plan/data.yaml'),project=str(run),name='fit',exist_ok=False,
    epochs=args.epochs,patience=12,imgsz=args.size,batch=args.batch,device=args.device,workers=0 if args.device=='cpu' else 2,
    optimizer='AdamW',lr0=.0005,lrf=.05,weight_decay=.0005,warmup_epochs=2,
    mosaic=.35,close_mosaic=5,mixup=0.,degrees=5,translate=.08,scale=.3,
    hsv_h=.012,hsv_s=.4,hsv_v=.35,fliplr=.5,flipud=0.,seed=42,deterministic=True,
    save=True,save_period=10,plots=True,cache=False,max_det=100)
  import ultralytics
  environment={'python':sys.version,'torch':torch.__version__,'ultralytics':ultralytics.__version__,
               'device':torch.cuda.get_device_name(0) if args.device!='cpu' else 'cpu'}
  write_json(run/'recipe.json',{'plan_fingerprint':plan['fingerprint'],'seed_sha256':sha(seed),'options':options,'environment':environment})
  shutil.copy2(root/'plan.json',run/'plan.json');YOLO(str(seed)).train(**options)
 write_json(run/'training-complete.json',{'last':str(checkpoint),'last_sha256':sha(checkpoint)})
 print('Saved checkpoints to',run/'fit/weights',flush=True)

def select(args):
 import torch
 if args.device=='cpu':torch.set_num_threads(6)
 root=args.root.resolve();run=args.run.resolve();plan=json.loads((root/'plan.json').read_text());dataset=Path(plan['dataset'])
 recipe=json.loads((run/'recipe.json').read_text())
 if recipe['plan_fingerprint']!=plan['fingerprint']:raise ValueError('Selection plan differs from training plan')
 out=run/'evaluation';out.mkdir(exist_ok=True)
 weights=run/'fit/weights';shutil.copy2(root/'weights/crop-refiner.pt',weights/'crop-refiner.pt')
 candidates={'baseline':root/'weights/baseline.pt','colleague':root/'weights/colleague.pt',
             'best':weights/'best.pt','last':weights/'last.pt'}
 for p in sorted(weights.glob('epoch*.pt')):candidates[p.stem]=p
 scores={};digests={};curves={}
 for name,path in candidates.items():
  if not path.is_file():continue
  digest=sha(path)
  if digest in digests:
   scores[name]=scores[digests[digest]];curves[name]=curves[digests[digest]];continue
  records=predict(path,plan['selection'],dataset,args.device,args.size)
  curves[name]=threshold_curve(records);references=[];minimum=0.
  if name!='baseline':
   references=[scores['baseline']];minimum=scores['baseline']['macro_f1']
  if name not in {'baseline','colleague'}:
   _,_,reference=choose_checkpoint({k:scores[k] for k in ('baseline','colleague') if k in scores})
   references.append(scores[reference]);minimum=scores[reference]['macro_f1']
  point=choose_threshold(curves[name],references,minimum)
  scores[name]=summarize(records,point['confidence']);digests[digest]=name
  write_json(out/(name+'-selection-predictions.json'),records);write_json(out/'selection-scores.json',scores)
 winner,candidate_passed,reference=choose_checkpoint(scores)
 config={'status':'public-development-selected','vocabulary':'four','weights_sha256':sha(candidates[winner]),
         'settings':{**service_settings().__dict__,'confidence':scores[winner]['confidence'],'image_size':args.size},
         'selection':'Public development selection with class/negative/count guards; not organizer test.'}
 export=run/'export';export.mkdir(exist_ok=True)
 shutil.copy2(candidates[winner],export/'selected.pt');shutil.copy2(root/'weights/crop-refiner.pt',export/'crop-refiner.pt')
 write_json(export/'selected.json',config)
 report={'winner':winner,'candidate_passed':candidate_passed,'reference':reference,'selection':scores,'plan_fingerprint':plan['fingerprint'],
         'warning':plan['warning'],'no_deployment_performed':True,'development_threshold_curves':curves,
         'threshold_selection':'Joint checkpoint/threshold selection on development only. Prefer the best feasible operating point under the unchanged class/count/negative guards; preserve the reference if none improves it.',
         'evaluation':'All detectors use identical size, NMS and conservative crop refiner. Confidence selected on development only; colleague TTA configuration is not used in this standardized comparison.'}
 if plan['audit'] and not args.skip_audit:
  audit_records=predict(candidates[winner],plan['audit'],dataset,args.device,args.size)
  report['public_audit']=summarize(audit_records,scores[winner]['confidence']);write_json(out/'audit-predictions.json',audit_records)
 write_json(export/'report.json',report);shutil.copy2(run/'recipe.json',export/'recipe.json')
 shutil.copy2(run/'plan.json',export/'dataset-plan.json')
 shutil.copy2(run/'fit/results.csv',export/'training-results.csv')
 with ZipFile(run/'schetfrukt-colab-results.zip','w',ZIP_DEFLATED) as z:
  for p in export.iterdir():z.write(p,p.name)
 print(json.dumps({'winner':winner,'candidate_passed':candidate_passed,'reference':reference,'result':str(run/'schetfrukt-colab-results.zip')},indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','train','select'])
 p.add_argument('--root',type=Path,default=Path('/content/schetfrukt-curated'));p.add_argument('--dataset',type=Path)
 p.add_argument('--run',type=Path,default=Path('/content/drive/MyDrive/SchetFrukt/runs/curated-001'))
 p.add_argument('--orchard-cap',type=int,default=4);p.add_argument('--epochs',type=int,default=40)
 p.add_argument('--batch',type=int,default=8);p.add_argument('--size',type=int,default=768);p.add_argument('--device',default='0')
 p.add_argument('--seed',choices=['baseline','colleague'],default='colleague');p.add_argument('--resume',action='store_true');p.add_argument('--skip-audit',action='store_true')
 a=p.parse_args()
 if a.orchard_cap<0:raise ValueError('Orchard cap must be >=0; 0 means all views')
 if a.stage=='prepare':prepare(a)
 elif a.stage=='train':train(a)
 else:select(a)
