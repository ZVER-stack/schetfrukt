import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from evaluate_robust import reviewed_view

class ReviewedValidationTests(unittest.TestCase):
    def test_review_excludes_ambiguous_frames_and_does_not_mutate_source(self):
        truth=[{'class':'orange','xyxy':[1,1,5,5]}]
        source=[{'image':name,'truth':truth} for name in ['whole.jpg','juice.jpg','ambiguous.jpg']]
        selected=reviewed_view(source,{'keep_original_labels':['whole.jpg'],'verified_negative':['juice.jpg']})
        self.assertEqual([r['image'] for r in selected],['whole.jpg','juice.jpg'])
        self.assertEqual(selected[0]['truth'],truth)
        self.assertEqual(selected[1]['truth'],[])
        self.assertEqual(source[1]['truth'],truth)

if __name__=='__main__':unittest.main()
