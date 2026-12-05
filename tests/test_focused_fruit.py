import unittest

import numpy as np
from PIL import Image, ImageDraw

from focused_fruit import focus_region, join_visible_fragment
from tight_fruit_boxes import _red_apple_at_edge, _trim_banana_shadow


class FruitFocusTests(unittest.TestCase):
    def test_focus_ignores_an_isolated_shallow_fruit_at_the_photo_edge(self):
        photo = Image.new('RGB', (720, 1280))
        banana = {'class': 'banana', 'xyxy': [307, 368, 605, 733]}
        apple = {'class': 'apple', 'xyxy': [100, 0, 465, 94]}
        self.assertEqual(focus_region(photo, [banana, apple]), (72, 226, 720, 874))

    def test_adds_visible_fragment_without_extending_past_it(self):
        photo = Image.new('RGB', (720, 1280), (100, 100, 104))
        ImageDraw.Draw(photo).ellipse((237, 508, 377, 562), fill=(206, 173, 73))
        front = {'class': 'banana', 'xyxy': [307, 368, 605, 733]}
        hidden = {'class': 'banana', 'xyxy': [402, 429, 581, 593]}
        join_visible_fragment(photo, hidden, front)
        self.assertEqual(hidden['xyxy'], [237, 429, 581, 593])

    def test_clipped_red_apple_keeps_the_photo_edge(self):
        photo = Image.new('RGB', (400, 230), (166, 153, 140))
        ImageDraw.Draw(photo).ellipse((79, -64, 300, 82), fill=(126, 44, 43))
        apple = {'class': 'apple', 'xyxy': [25, 0, 355, 99]}
        self.assertEqual(_red_apple_at_edge(np.asarray(photo), apple), [77, 0, 303, 85])

    def test_shadow_trim_requires_a_wide_banana_coloured_component(self):
        photo = Image.new('RGB', (360, 160), (90, 85, 81))
        ImageDraw.Draw(photo).rectangle((27, 28, 326, 135), fill=(204, 173, 64))
        banana = {'class': 'banana', 'xyxy': [20, 12, 335, 140]}
        self.assertEqual(_trim_banana_shadow(np.asarray(photo), banana)['xyxy'], [20, 26, 335, 140])
