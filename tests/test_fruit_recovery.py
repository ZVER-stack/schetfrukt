import unittest
from fruit_recovery import reconcile, verify_existing
from PIL import Image
from core import Settings
from fruit_recovery import FruitRecovery
from types import SimpleNamespace
from unittest.mock import Mock
from test_refinement import Rows


def box(name='apple', score=.8, xyxy=None):
    return {'class':name, 'confidence':score, 'xyxy':xyxy or [0,0,100,100]}


class RecoveryTests(unittest.TestCase):
    def test_existing_frame_verification_requires_scene_confirmation(self):
        for names, shade, expected in [(['pear','pear'],220,False),(['apple','pear'],220,True),(['banana','banana'],50,True)]:
            with self.subTest(names=names,shade=shade):
                existing=[box(name,.8,[10+i*150,10,110+i*150,110]) for i,name in enumerate(names)]
                rows=[[*b['xyxy'],.95,('apple','banana','pear','orange').index(b['class'])] for b in existing]
                model=object.__new__(FruitRecovery);model.model=Mock()
                model.model.names=dict(enumerate(('apple','banana','pear','orange')))
                model.model.predict.return_value=[SimpleNamespace(boxes=SimpleNamespace(data=Rows(rows)))]
                model.refiner=Mock()
                def probabilities(photo,boxes):
                    result=[]
                    for b in boxes:
                        p=[0.0]*8;p[('apple','banana','pear','orange').index(b['class'])]=.95;p[7]=.05;result.append(p)
                    return result
                model.refiner.probabilities.side_effect=probabilities
                _,enabled=model.predict(Image.new('RGB',(400,400),(shade,shade,shade)),existing)
                self.assertEqual(enabled,expected)

    def test_components_are_required_together_and_backbone_filter_is_mandatory(self):
        for kwargs in ({'recovery_weights_sha256':'a'}, {'recovery_refiner_sha256':'b'},
                       {'recovery_weights_sha256':'a','recovery_refiner_sha256':'b'}):
            with self.assertRaises(ValueError):
                Settings(**kwargs)
        Settings(refiner=True,recovery_weights_sha256='a',recovery_refiner_sha256='b')

    def test_confirmed_lookalike_and_weak_ambiguous_fragment_are_rejected(self):
        photo=Image.new('RGB',(500,500))
        boxes=[box('pear',.8,[10,10,100,100]),box('pear',.4,[200,200,300,300])]
        probs=[[.01,0,.01,0,0,0,0,.98],[.2,.1,.35,.05,.1,.1,.05,.05]]
        self.assertEqual(verify_existing(photo,boxes,probs),[])

    def test_clipped_class_correction_keeps_geometry_and_uses_smaller_score(self):
        photo=Image.new('RGB',(500,500));old=box('pear',.8,[400,0,500,70])
        result=verify_existing(photo,[old],[[.65,.01,.1,.04,.05,.05,.05,.05]])
        self.assertEqual(result,[{**old,'class':'apple','confidence':.65}])
        self.assertEqual(old['class'],'pear')

    def test_existing_object_not_counted_twice_across_classes(self):
        existing=[box()]
        self.assertEqual(reconcile(existing,[box('pear',.99)],[[.02,0,.96,0,0,0,0,.02]]),existing)

    def test_weak_conflict_needs_detector_and_classifier_confirmation(self):
        old=[box('orange',.47)]
        result=reconcile(old,[box('orange',.75)],[[.9,0,0,.05,0,0,0,.05]])
        self.assertEqual(result[0]['class'],'apple')
        self.assertEqual(result[0]['xyxy'],old[0]['xyxy'])
        self.assertEqual(old[0]['class'],'orange')
        self.assertEqual(reconcile(old,[box('orange',.69)],[[.9,0,0,.05,0,0,0,.05]]),old)

    def test_nontarget_and_ambiguous_crop_do_not_create_fruit(self):
        self.assertEqual(reconcile([], [box()], [[.02,0,0,0,0,0,0,.98]]),[])
        self.assertEqual(reconcile([], [box()], [[.50,0,.45,0,0,0,0,.05]]),[])

    def test_distinct_clipped_fruit_is_added_with_conservative_score(self):
        old=[box()];new=box('banana',.88,[200,0,300,150])
        result=reconcile(old,[new],[[0,.95,0,0,0,0,0,.05]])
        self.assertEqual(result,[*old,new])
        self.assertEqual(reconcile(old,[new],[[0,.95,0,0,0,0,0,.05]],max_det=1),old)

    def test_duplicate_auxiliary_proposals_and_low_crop_score(self):
        result=reconcile([], [box(score=.8),box(score=.7)], [[.9,0,0,0,0,0,0,.1]]*2)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['confidence'],.8)
