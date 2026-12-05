import threading,unittest
from unittest.mock import Mock
from types import SimpleNamespace
from PIL import Image
from core import Detector,Settings,calibrate_score

class Rows:
    def __init__(self,rows):self.rows=rows
    def cpu(self):return self
    def tolist(self):return self.rows

class CropRefinementTests(unittest.TestCase):
    def detector(self,rows):
        detector=Detector.__new__(Detector)
        detector.settings=Settings(confidence=.005,refiner=True)
        detector.device='cpu';detector.lock=threading.Lock();detector.classes={0:'apple',1:'banana',2:'pear',3:'orange'}
        detector.model=SimpleNamespace(predict=lambda **kwargs:[SimpleNamespace(boxes=SimpleNamespace(data=Rows(rows)))])
        detector.refiner=SimpleNamespace(probabilities=lambda photo,boxes:[[0,0,0,0,0,0,1,0] for _ in boxes])
        return detector

    def test_tiny_low_score_fruit_survives_when_crop_classifier_cannot_process_it(self):
        model=self.detector([[1,2,6,7,.01,1]])
        boxes,_=model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertEqual(len(boxes),1)
        self.assertEqual(boxes[0]['class'],'banana')
        self.assertEqual(boxes[0]['confidence'],.01)

    def test_rejects_high_score_peach_confusion_without_losing_other_proposals(self):
        model=self.detector([[10,10,70,70,.95,0],[1,2,6,7,.01,1]])
        boxes,_=model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertEqual([box['class'] for box in boxes],['banana'])

    def test_apple_only_filter_leaves_high_confidence_banana_untouched(self):
        model=self.detector([[10,10,70,70,.95,0],[12,14,82,88,.9,1]])
        model.settings=Settings(refiner=True,refiner_classes=('apple',))
        boxes,_=model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertEqual([box['class'] for box in boxes],['banana'])
        self.assertEqual(boxes[0]['confidence'],.9)

    def test_filter_does_not_merge_nested_individual_fruit_without_relabeling(self):
        model=self.detector([[0,0,90,90,.9,1],[10,10,30,30,.8,1]])
        model.settings=Settings(refiner=True,refiner_classes=('apple',),refiner_relabel=1.)
        boxes,_=model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertEqual(len(boxes),2)

    def test_normal_inference_skips_unreturnable_crops_but_full_scores_retains_them(self):
        model=self.detector([[10,10,70,70,.1,0],[12,14,82,88,.9,1]])
        model.settings=Settings(confidence=.5,refiner=True,refiner_classes=('apple',))
        model.refiner=Mock();model.refiner.probabilities.return_value=[[0,0,0,0,0,0,1,0]]
        normal,_=model.predict(Image.new('RGB',(100,100)))
        model.refiner.probabilities.assert_not_called();self.assertEqual([b['class'] for b in normal],['banana'])
        model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertEqual(len(model.refiner.probabilities.call_args.args[1]),1)

    def test_calibration_changes_operating_point_without_changing_boxes_or_score_order(self):
        import math
        shift=math.log(.3/.7)
        self.assertAlmostEqual(calibrate_score(.7,shift),.5)
        self.assertEqual(calibrate_score(.3,0),.3)
        model=self.detector([[10,10,70,70,.6,0],[12,14,82,88,.8,0]])
        model.refiner=None;model.settings=Settings(confidence=.5,class_score_offsets=(shift,0,0,0))
        boxes,_=model.predict(Image.new('RGB',(100,100)))
        self.assertEqual(len(boxes),1);self.assertEqual(boxes[0]['xyxy'],[12,14,82,88])
        scores,_=model.predict(Image.new('RGB',(100,100)),full_scores=True)
        self.assertLess(scores[0]['confidence'],scores[1]['confidence'])
        for values in [(0,0,0),(0,0,0,float('nan')),(0,0,0,6)]:
            with self.assertRaises(ValueError):Settings(class_score_offsets=values)

if __name__=='__main__':unittest.main()
