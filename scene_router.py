"""Frozen fruit-classifier features and a learned orchard/general scene gate."""
from pathlib import Path
from crop_refiner import transform

def feature_identity(model):
 import hashlib
 digest=hashlib.sha256()
 for name,tensor in sorted(model.features.state_dict().items()):
  digest.update(name.encode());digest.update(str(tensor.dtype).encode());digest.update(str(tuple(tensor.shape)).encode());digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
 return digest.hexdigest()

def features(model,inputs):
 return model.avgpool(model.features(inputs)).flatten(1)

class SceneRouter:
 def __init__(self,path,refiner,refiner_sha):
  import torch
  state=torch.load(Path(path),map_location='cpu',weights_only=True)
  if 'feature_state_sha256' in state:
   if state['feature_state_sha256']!=feature_identity(refiner.model):raise ValueError('Scene router feature backbone differs')
  elif state['feature_sha256']!=refiner_sha:raise ValueError('Scene router feature model differs')
  self.mean=state['mean'];self.scale=state['scale'];self.weight=state['weight'];self.bias=state['bias'];self.model=refiner.model
 def probability(self,photo):
  import torch
  with torch.inference_mode():
   x=features(self.model,transform(photo).unsqueeze(0));z=(x-self.mean)/self.scale
   return float(torch.sigmoid(z@self.weight+self.bias).item())
