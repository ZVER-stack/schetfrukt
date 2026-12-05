import unittest
from tools.evaluate_orange_balanced import known_cases_safe

def pear(x=0):return {'class':'pear','xyxy':[x,0,x+10,10]}
def prediction(x=0):return {**pear(x),'confidence':.8}

class KnownCaseGuardTests(unittest.TestCase):
 def test_hidden_fruit_loss_is_not_hidden_by_equal_total_count(self):
  old=[{'image':'a','truth':[pear(),pear(20)],'boxes':[prediction()]},
       {'image':'b','truth':[pear()],'boxes':[prediction()]}]
  new=[{**old[0],'boxes':[prediction(),prediction(20)]},{**old[1],'boxes':[]}]
  self.assertFalse(known_cases_safe(new,old,.5))

 def test_correct_extra_detection_is_allowed(self):
  old=[{'image':'a','truth':[pear(),pear(20)],'boxes':[prediction()]}]
  new=[{**old[0],'boxes':[prediction(),prediction(20)]}]
  self.assertTrue(known_cases_safe(new,old,.5))

 def test_box_location_matters_when_count_is_unchanged(self):
  old=[{'image':'a','truth':[pear()],'boxes':[prediction()]}]
  self.assertFalse(known_cases_safe([{**old[0],'boxes':[prediction(50)]}],old,.5))

 def test_different_annotations_are_rejected(self):
  old=[{'image':'a','truth':[pear()],'boxes':[prediction()]}]
  with self.assertRaises(ValueError):known_cases_safe([{**old[0],'truth':[pear(20)]}],old,.5)

if __name__=='__main__':unittest.main()
