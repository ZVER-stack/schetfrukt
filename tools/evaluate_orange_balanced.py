"""Compare a completed orange run on development and known regressions, without deployment."""
import argparse,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tools.colab_curated as c
from tools import colab_orange_balanced as balanced
from metrics import working_metrics
KNOWN_SHA='d65d7ae0c3e174b1a28b3215a661c5b8eca8f0e59660ee9fefa8f6fbd391bf34'

def known_cases_safe(candidate,reference,threshold,reference_threshold=.45):
 """Averages must not hide losing a particular previously detected occluded fruit."""
 if [r['image'] for r in candidate]!=[r['image'] for r in reference]:raise ValueError('Different known-case identities')
 for row,old in zip(candidate,reference):
  if row['truth']!=old['truth']:raise ValueError('Different known-case labels')
  a=working_metrics([row],threshold);b=working_metrics([old],reference_threshold)
  for cl in c.NAMES:
   x,y=a['classes'][cl],b['classes'][cl]
   if x['tp']<y['tp'] or x['fp']>y['fp'] or x['mae']>y['mae']:return False
 return True

def groups(records,threshold,full=False):
 result={}
 for source in ['own','public','orange-development','known-regression','user-known-training','known-orange']:
  subset=[r for r in records if (r['source'] not in {'own','orange-development','known-regression','user-known-training','known-orange'} if source=='public' else r['source']==source)]
  if not subset:raise ValueError('Missing development partition '+source)
  if full:score=c.summarize(subset,threshold)
  else:
   score=working_metrics(subset,threshold);score['by_source']=c.source_scores(subset,threshold)
   score['negative_false_positives']=sum(sum(b['confidence']>=threshold for b in r['boxes']) for r in subset if not r['truth'])
  result[source]=score
 return result

def acceptable(scores,reference,records,baseline,threshold):
 for part in ['own','public','known-regression']:
  if not c.safe_score(scores[part],reference[part]):return False
  if scores[part]['negative_false_positives']>reference[part]['negative_false_positives']:return False
 if scores['known-orange']['classes']['orange']['f1']<reference['known-orange']['classes']['orange']['f1']:return False
 if scores['orange-development']['classes']['orange']['f1']<reference['orange-development']['classes']['orange']['f1']:return False
 a=[r for r in records if r['source']=='user-known-training'];b=[r for r in baseline if r['source']=='user-known-training']
 return known_cases_safe(a,b,threshold)

def evaluate(a):
 import torch
 torch.set_num_threads(a.threads)
 if not (a.run/'training-complete.json').is_file():raise ValueError('Training has not completed; preserve the run and its checkpoints')
 plan=balanced.prepare(a.root,a.public,a.own);public=json.loads((a.public/'plan.json').read_text())
 archive=a.root/'downloads/known-scenes-development.zip';c.fetch(archive,f'{c.RELEASE}/{balanced.TAG}/known-scenes-development.zip',KNOWN_SHA)
 known=a.root/'known-development';c.extract(archive,known);known_rows=json.loads((known/'manifest.json').read_text())
 if len(known_rows)!=27:raise ValueError('Known-case manifest differs')
 for r in known_rows:
  if c.sha(known/r['output'])!=r['sha256'] or c.sha(known/r['label'])!=r['label_sha256']:raise ValueError('Known development image or label changed')
 own=[{**r,'source':'own'} for r in json.loads((a.own/'own/manifest.json').read_text()) if r['split']=='val']
 oranges=[{**r,'source':'orange-development'} for r in json.loads((a.root/'orange/manifest.json').read_text()) if r['role']=='val']
 partitions=[(own,a.own/'own'),(public['selection'],Path(public['dataset'])),(oranges,a.root/'orange'),(known_rows,known)]
 assert sum(len(rr) for rr,_ in partitions)==411
 out=a.run/'development-evaluation';out.mkdir(exist_ok=True)
 models={'baseline':a.public/'weights/baseline.pt','own_seed':a.root/'downloads/own-adapted-seed.pt','best':a.run/'fit/weights/best.pt','last':a.run/'fit/weights/last.pt'}
 predictions={};fixed={};seen={}
 for name,path in models.items():
  digest=c.sha(path);identity={'weights_sha256':digest,'plan_fingerprint':plan['fingerprint'],'known_archive_sha256':KNOWN_SHA,'image_size':640,'settings':c.service_settings().__dict__}
  folder=out/name;folder.mkdir(exist_ok=True);cache=folder/'predictions.json';stamp=folder/'identity.json'
  if digest in seen:records=predictions[seen[digest]]
  elif cache.exists():
   if json.loads(stamp.read_text())!=json.loads(json.dumps(identity)):raise ValueError('Cached evaluation differs')
   records=json.loads(cache.read_text())
  else:
   weights=folder/'weights/model.pt';weights.parent.mkdir(exist_ok=True);shutil.copy2(path,weights);shutil.copy2(a.public/'weights/crop-refiner.pt',weights.parent/'crop-refiner.pt')
   records=[]
   for entries,data in partitions:records+=c.predict(weights,entries,data,a.device,640)
  predictions[name]=records;seen[digest]=name;c.write_json(cache,records);c.write_json(stamp,identity)
  fixed[name]=groups(records,.45,full=True);c.write_json(folder/'fixed-045-report.json',fixed[name])
  print(name,{p:round(s['macro_f1'],4) for p,s in fixed[name].items()},flush=True)
 baseline=predictions['baseline'];reference=fixed['baseline'];eligible=[];curves={}
 for name,records in predictions.items():
  if name=='baseline':continue
  curves[name]=[]
  for integer in range(25,71,5):
   threshold=integer/100;scores=groups(records,threshold);safe=acceptable(scores,reference,records,baseline,threshold)
   improved=scores['own']['macro_f1']>reference['own']['macro_f1']+.005 and scores['public']['macro_f1']>=reference['public']['macro_f1']
   curves[name].append({'confidence':threshold,'safe':safe,'improved':improved,'groups':scores})
   if safe and improved:
    rank=(sum(scores[p]['macro_f1'] for p in ['own','public'])+scores['orange-development']['classes']['orange']['f1'])/3
    eligible.append((rank,name,threshold))
 selected=max(eligible) if eligible else None
 report={'status':'development-candidate-passed' if selected else 'no-safe-development-replacement','selected':None if selected is None else {'name':selected[1],'confidence':selected[2],'weights_sha256':c.sha(models[selected[1]])},'reference':reference,'fixed_045':fixed,'threshold_curves':curves,'no_deployment_performed':True,'warning':'Repeated development selection, not organizer test or an independent final quality estimate. Known27 include user7 training cases; new orange audit18 was NOT predicted or used for selection. A passing result still needs frozen-profile audit and complete service verification.'}
 c.write_json(out/'report.json',report)
 print(json.dumps({'status':report['status'],'selected':report['selected'],'report':str(out/'report.json')},ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['root','public','own','run']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--device',default='0');p.add_argument('--threads',type=int,default=2)
 evaluate(p.parse_args())
