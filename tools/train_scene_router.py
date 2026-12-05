"""Learn a source-supervised gate from training partitions only, never development photos."""
import sys,json,argparse,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from PIL import Image
from crop_refiner import CropRefiner,transform
from scene_router import features,feature_identity
from tools.colab_curated import write_json,sha

def main(a):
 torch.set_num_threads(6);torch.manual_seed(20261205)
 plan=json.loads(a.plan.read_text());own=json.loads((a.own/'manifest.json').read_text(encoding='utf-8'));data=Path(plan['dataset'])
 rows=[{'path':str(data/r['output']),'orchard':int(r['source'] in {'apple76','apple81','pear640'}),'source':r['source'],'group':r['split_group'],'sha256':r['sha256']} for r in plan['train']]
 rows += [{'path':str(a.own/r['output']),'orchard':0,'source':'own','group':r['group'],'sha256':r['prepared_sha256']} for r in own if r['split']=='train']
 identity=hashlib.sha256(json.dumps({'rows':rows,'features_sha':sha(a.refiner)},sort_keys=True).encode()).hexdigest()
 a.output.parent.mkdir(parents=True,exist_ok=True);cache=a.output.with_suffix('.features.npz')
 if cache.exists():
  saved=np.load(cache);assert str(saved['identity'])==identity;X=torch.from_numpy(saved['X'])
 else:
  model=CropRefiner(a.refiner).model;chunks=[]
  with torch.inference_mode():
   for start in range(0,len(rows),32):
    inputs=[]
    for r in rows[start:start+32]:
     with Image.open(r['path']) as im:inputs.append(transform(im))
    chunks.append(features(model,torch.stack(inputs)).numpy())
    if start%320==0:print('SCENE FEATURES',start,'/',len(rows),flush=True)
  X=torch.from_numpy(np.concatenate(chunks));np.savez_compressed(cache,X=X.numpy(),identity=identity)
 y=torch.tensor([r['orchard'] for r in rows],dtype=torch.float32)
 mean=X.mean(0);scale=X.std(0).clamp(min=.1);Z=(X-mean)/scale
 weight=torch.zeros(Z.shape[1],requires_grad=True);bias=torch.zeros(1,requires_grad=True)
 sample=torch.tensor([3. if r['source']=='own' else 1. for r in rows]);sample[y==0]/=sample[y==0].sum();sample[y==1]/=sample[y==1].sum();sample/=2
 optimizer=torch.optim.LBFGS([weight,bias],lr=.5,max_iter=150,line_search_fn='strong_wolfe')
 def closure():
  optimizer.zero_grad();loss=(torch.nn.functional.binary_cross_entropy_with_logits(Z@weight+bias,y,reduction='none')*sample).sum()+.01*weight.square().sum()/2;loss.backward();return loss
 optimizer.step(closure)
 frozen_model=CropRefiner(a.refiner).model
 torch.save({'mean':mean,'scale':scale,'weight':weight.detach(),'bias':bias.detach(),'feature_sha256':sha(a.refiner),'feature_state_sha256':feature_identity(frozen_model),'training_identity':identity},a.output)
 probs=torch.sigmoid(Z@weight.detach()+bias.detach());accuracy=float(((probs>=.5)==y.bool()).float().mean())
 write_json(a.output.with_suffix('.recipe.json'),{'training_only':True,'identity':identity,'feature_sha256':sha(a.refiner),'rows':rows,'source_supervision':'apple76/apple81/pear640=orchard; other public train plus own train=general. This is a gate, not a fruit classifier.','own_weight':3,'l2':.01,'training_accuracy_only':accuracy,'warning':'Training fit is not generalization evidence. Validate complete routed detector on held-out development groups.'})
 print('ROUTER READY',len(rows),'training fit',accuracy,'sha',sha(a.output),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--own',type=Path,required=True);p.add_argument('--refiner',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
