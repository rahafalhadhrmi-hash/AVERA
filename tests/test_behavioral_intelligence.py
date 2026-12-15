import unittest
from analyzers.behavioral_intelligence import analyze
class TestBehavior(unittest.TestCase):
    def test_groups(self):
        def item(e,lat,lon):
            return {'evidence_id':e,'analysis':{'status':'recovered','extracted':{'valid_timestamp_rows':100,'valid_gps_rows':100,'latitude_min':lat,'latitude_max':lat+.0001,'longitude_min':lon,'longitude_max':lon+.0001,'time_start':'2017-01-01T00:00:00+00:00','time_end':'2017-01-01T00:10:00+00:00'}}}
        f,h,a=analyze({'evidence_items':[item('A',31,120),item('B',31,120),item('C',39,-106)]})
        self.assertTrue(any('Nearby' in x for x in f)); self.assertTrue(any('Widely separated' in x for x in f)); self.assertTrue(h and a)
    def test_empty(self): self.assertEqual(analyze({}),([],[],[]))
    def test_sparse(self):
        f,h,a=analyze({'evidence_items':[{'evidence_id':'A','analysis':{'status':'recovered','extracted':{'valid_timestamp_rows':2,'valid_gps_rows':0,'min_altitude_m':0,'max_altitude_m':0}}}]})
        self.assertTrue(any('initialization' in x for x in h)); self.assertFalse(f)
