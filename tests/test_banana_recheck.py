import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from banana_recheck import is_large_background, split_proposal


class BananaRecheckTests(unittest.TestCase):
    def test_rejects_edge_spanning_background_with_classifier_support(self):
        photo = Image.new('RGB', (800, 1000))
        pear = {'class': 'pear', 'confidence': .55, 'xyxy': [0, 500, 700, 1000]}
        background = [.08, .07, .13, .02, .06, .05, .06, .53]
        pear_scores = [.03, .01, .70, .02, .04, .05, .02, .13]
        self.assertTrue(is_large_background(photo, pear, background))
        self.assertFalse(is_large_background(photo, pear, pear_scores))
        self.assertFalse(is_large_background(photo, {**pear, 'xyxy': [0, 800, 180, 1000]}, background))
        self.assertFalse(is_large_background(photo, {**pear, 'confidence': .90}, background))

    def test_requires_two_distinct_classifier_confirmed_bananas(self):
        photo = Image.new('RGB', (600, 600))
        seed = {'class': 'banana', 'confidence': .23, 'xyxy': [100, 100, 500, 500]}
        detector = SimpleNamespace(
            settings=SimpleNamespace(score_floor=.001, confidence=.35, nms_iou=.6, image_size=640, max_det=100),
            model=Mock(), refiner=Mock(), device='cpu', classes={1: 'banana'},
        )
        # Coordinates from a 480x480 crop rotated clockwise.
        first = [70, 70, 400, 190, .39, 1]
        second = [50, 250, 390, 400, .34, 1]
        duplicate = [72, 74, 398, 188, .31, 1]
        data = Mock()
        detector.model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=data))]
        banana = [.01, .92, .01, .01, .01, .01, .01, .02]
        background = [.02, .09, .02, .03, .04, .03, .03, .74]
        detector.refiner.probabilities.return_value = [banana, banana, banana]
        data.cpu.return_value.tolist.return_value = [first, second, duplicate]
        found = split_proposal(detector, photo, seed, [], padding=(.10, .10))
        self.assertEqual([b['xyxy'] for b in found], [[130, 140, 250, 470], [310, 150, 460, 490]])
        detector.refiner.probabilities.return_value = [banana, background, banana]
        self.assertEqual(split_proposal(detector, photo, seed, [], padding=(.10, .10)), [])
