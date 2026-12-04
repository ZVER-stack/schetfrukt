import unittest
from detection_views import regions,map_box,merge
class ViewTests(unittest.TestCase):
    def test_views_cover_boundaries_and_have_bounded_cost(self):
        views=regions(6000,4000,384)
        self.assertLessEqual(len(views),16)
        self.assertTrue(any(r[0]==0 and r[1]==0 for r in views))
        self.assertTrue(any(r[2]==6000 and r[3]==4000 for r in views))
        self.assertEqual(regions(100,100,384),[])
    def test_coordinates_and_truncated_crop_edges(self):
        self.assertEqual(map_box([10,20,60,70],(100,200,300,400),500,600),[110,220,160,270])
        self.assertIsNone(map_box([0,20,60,70],(100,200,300,400),500,600))
        self.assertEqual(map_box([0,20,60,70],(0,200,200,400),500,600),[0,220,60,270])
    def test_merge_removes_same_instance_but_retains_neighbors_and_other_classes(self):
        a={'class':'apple','confidence':.9,'xyxy':[10,10,110,110]}
        duplicate={'class':'apple','confidence':.8,'xyxy':[12,12,108,108]}
        neighbor={'class':'apple','confidence':.7,'xyxy':[90,10,190,110]}
        pear={'class':'pear','confidence':.6,'xyxy':[10,10,110,110]}
        self.assertEqual(merge([a,duplicate,neighbor,pear]),[a,neighbor,pear])
    def test_overlap_preserves_multiple_instances_seen_in_one_view(self):
        a={'class':'banana','confidence':.95,'xyxy':[10,10,110,110],'_view':1}
        b={'class':'banana','confidence':.94,'xyxy':[35,10,135,110],'_view':1}
        c={'class':'banana','confidence':.9,'xyxy':[11,10,111,110],'_view':0}
        d={'class':'banana','confidence':.89,'xyxy':[36,10,136,110],'_view':0}
        self.assertEqual(merge([a,b,c,d]),[a,b])
