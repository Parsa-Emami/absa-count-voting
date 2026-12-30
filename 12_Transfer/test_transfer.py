"""Tests for tuple normalization, count clipping, vote and resampling semantics."""
import sys,unittest
from pathlib import Path
from collections import Counter
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import transfer as t
import numpy as np
class TransferTests(unittest.TestCase):
    def test_arity(self):
        with self.assertRaises(ValueError):t.extract([['food']],'acsa','acsa')
    def test_no_sentiment_invention(self):
        with self.assertRaises(ValueError):t.extract(['food'],'acd','acsa')
    def test_empty(self):
        self.assertEqual(t.extract({'output':'0','predictions':[]},'acd','acd'),Counter())
    def test_german_tasd(self):
        self.assertEqual(t.extract(['service:negative:a:b'],'tasd','acsa'),Counter({('service','negative'):1}))
    def test_nested_quotes(self):
        self.assertEqual(t.extract({'predictions':[["'service'","'positive'"]]},'acsa','acsa'),Counter({('service','positive'):1}))
    def test_projection(self):
        self.assertEqual(t.extract([['A','negative'],['a','positive']],'acsa','acd'),Counter({('a',):2}))
    def test_upper_and_lower(self):
        streams=[[Counter(a=4)],[Counter(b=3,a=2)]]
        self.assertEqual(t.combine(streams),[Counter(a=4,b=3)])
        self.assertEqual(t.combine(streams,False),[Counter(a=2)])
    def test_three_and_clipping(self):
        data=[[Counter(a=3,b=9,c=1)],[Counter(a=1,b=9)],[Counter(a=7,b=1)]]
        self.assertEqual(t.combine(data),[Counter(a=3,b=7)])
    def test_cluster_normalization(self):
        self.assertEqual(t.textkey('Ｆoo\u200b'),t.textkey('Foo'))
    def test_set_vs_counts(self):
        np.testing.assert_array_equal(t.measures([Counter(a=3,b=2)],[Counter(a=1)]),[[2,3,2,6]])
    def test_holm(self):
        np.testing.assert_allclose(t.holm([.02,.03,.01,.005]),[.04,.04,.03,.02])
    def test_invariant(self):
        x=np.ones((3,5,2,2));r=t.test(x,0,800,1000)
        self.assertEqual((r['gain_pp'],r['p'],r['active_clusters']),(0,1,0))
    def test_one_cluster(self):
        x=np.ones((1,5,2,2));x[:,0,1,0]=0
        r=t.test(x,0,400,500)
        self.assertEqual((r['gain_pp'],r['lo_pp'],r['hi_pp'],r['p']),(-20,-20,-20,1))
    def test_two_disjoint_clusters(self):
        x=np.ones((2,5,2,2));x[:,:,0,0]=0
        r=t.test(x,1,500,5000)
        self.assertEqual(r['gain_pp'],100)
        self.assertLess(abs(r['p']-.5),.03)
    def test_whole_seed_vector(self):
        x=np.ones((3,2,2,2));x[:,0,1,0]=0;x[:,1,0,0]=0
        r=t.test(x,1,600,400)
        self.assertEqual((r['gain_pp'],r['lo_pp'],r['hi_pp'],r['p']),(0,0,0,1))
if __name__=='__main__':unittest.main(verbosity=2)
