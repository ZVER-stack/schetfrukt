import threading,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from PIL import Image
from core import Detector,Settings
from serve import model_signature

class SceneRoutingTests(unittest.TestCase):
 def test_routing_requires_verified_components_and_refiner(self):
  for kw in [dict(scene_router_sha256='a'),dict(orchard_weights_sha256='b'),dict(scene_router_sha256='a',orchard_weights_sha256='b')]:
   with self.assertRaises(ValueError):Settings(**kw)
  for kw in [dict(scene_router_threshold=0),dict(scene_router_threshold=1),dict(orchard_image_size=321)]:
   with self.assertRaises(ValueError):Settings(**kw)

 def detector(self,probability):
  d=object.__new__(Detector);d.settings=Settings(refiner=True,scene_router_sha256='a',orchard_weights_sha256='b')
  d.scene_router=Mock();d.scene_router.probability.return_value=probability
  d.orchard_detector=Mock();d.orchard_detector.predict.return_value=([{'class':'pear','confidence':.7,'xyxy':[1,1,5,5]}],3.)
  d.lock=threading.Lock();d.device='cpu';d.model=Mock();d.refiner=None;d.classes={0:'apple'}
  result=Mock();result.boxes.data.cpu.return_value.tolist.return_value=[[1,1,5,5,.3,0],[2,2,6,6,.1,0]]
  d.model.predict.return_value=[result]
  return d

 def test_orchard_route_propagates_score_mode_and_skips_general_model(self):
  d=self.detector(.9);photo=Image.new('RGB',(16,16));boxes,elapsed=d.predict(photo,full_scores=True)
  self.assertEqual(boxes[0]['class'],'pear');self.assertGreaterEqual(elapsed,0)
  d.orchard_detector.predict.assert_called_once_with(photo,full_scores=True);d.model.predict.assert_not_called()

 def test_general_route_keeps_normal_confidence_filtering(self):
  d=self.detector(.1);photo=Image.new('RGB',(16,16));boxes,_=d.predict(photo)
  self.assertEqual(len(boxes),1);self.assertEqual(boxes[0]['class'],'apple');d.orchard_detector.predict.assert_not_called()
  all_boxes,_=d.predict(photo,full_scores=True);self.assertEqual(len(all_boxes),2)

 def test_component_changes_change_history_signature(self):
  a=Mock(weights_hash='same');a.settings=Settings(refiner=True,scene_router_sha256='a',orchard_weights_sha256='b')
  b=Mock(weights_hash='same');b.settings=Settings(refiner=True,scene_router_sha256='a',orchard_weights_sha256='c')
  self.assertNotEqual(model_signature(a),model_signature(b))

 def test_router_accepts_a_new_crop_head_only_with_identical_feature_backbone(self):
  import torch
  from scene_router import SceneRouter,feature_identity
  model=SimpleNamespace(features=torch.nn.Linear(2,3),classifier=torch.nn.Linear(3,8))
  state={'feature_state_sha256':feature_identity(model),'mean':torch.zeros(3),'scale':torch.ones(3),'weight':torch.zeros(3),'bias':torch.zeros(1)}
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'gate.pt';torch.save(state,p)
   model.classifier=torch.nn.Linear(3,8)
   SceneRouter(p,SimpleNamespace(model=model),'new-full-file-hash')
   with torch.no_grad():model.features.weight.add_(1.)
   with self.assertRaisesRegex(ValueError,'backbone'):SceneRouter(p,SimpleNamespace(model=model),'same-full-file-hash')

if __name__=='__main__':unittest.main()
