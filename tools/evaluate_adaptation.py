"""Cache service-pipeline detections on own development and fixed public development."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tools.colab_curated as c

def main(a):
 import torch
 torch.set_num_threads(a.threads)
 a.output.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((a.own/'manifest.json').read_text(encoding='utf-8'))
 own=[{**r,'source':'own'} for r in manifest if r['split']=='val']
 identity={'weights':c.sha(a.weights),'own_manifest':c.sha(a.own/'manifest.json'),'size':a.size,'refiner':c.ASSETS['refiner'][1]}
 identity['code']={name:c.sha(Path(__file__).resolve().parents[1]/name) for name in ['core.py','crop_refiner.py','scene_router.py','metrics.py']}
 settings=None
 if a.config:
  from core import config
  settings,expected,_=config(a.config)
  if expected and identity['weights']!=expected:raise ValueError('Configured detector hash differs')
  identity['configuration']=json.loads(a.config.read_text(encoding='utf-8-sig'))
  identity['refiner']=settings.refiner_sha256
 if a.plan:identity['public_plan']=c.sha(a.plan)
 cache=a.output/'predictions.json';stamp=a.output/'identity.json'
 if cache.exists():
  if json.loads(stamp.read_text())!=identity:raise ValueError('Cached evaluation differs')
  records=json.loads(cache.read_text())
 else:
  records=c.predict(a.weights,own,a.own,a.device,a.size,settings=settings)
  if a.plan:
   plan=json.loads(a.plan.read_text());records+=c.predict(a.weights,plan['selection'],Path(plan['dataset']),a.device,a.size,settings=settings)
  c.write_json(cache,records);c.write_json(stamp,identity)
 report={'identity':identity,'groups':{}}
 for name,subset in [('own',[r for r in records if r['source']=='own']),('public',[r for r in records if r['source']!='own'])]:
  if not subset:continue
  report['groups'][name]={'fixed':c.summarize(subset,a.confidence),'threshold_curve':c.threshold_curve(subset)}
 c.write_json(a.output/'report.json',report)
 print(json.dumps({k:{n:v['fixed'][n] for n in ['macro_f1','count_mae','negative_false_positives']} for k,v in report['groups'].items()}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',type=Path,required=True);p.add_argument('--own',type=Path,required=True);p.add_argument('--plan',type=Path);p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--size',type=int,default=640);p.add_argument('--confidence',type=float,default=.45);p.add_argument('--threads',type=int,default=3);main(p.parse_args())
