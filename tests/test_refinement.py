import threading,unittest
from types import SimpleNamespace
from PIL import Image
from core import Detector,Settings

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

if __name__=='__main__':unittest.main()
