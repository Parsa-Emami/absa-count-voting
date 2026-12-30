"""Synthetic-only invariants and consistency checks on published totals."""
import unittest
import csv
from pathlib import Path
from itertools import product
from fractions import Fraction
from spanish import (Row,projection,scores,grouped,rate,decode,choose_weight,partition,holm,cohorts,
                     np,swap_p,LEVELS,describe)

def row(rid,text,op=0,eligible=True):
    counts=np.zeros(72,dtype=int)
    counts[0]=op
    return Row(rid,text,counts,eligible)

class Exhaustive:
    def integers(self,start,stop,shape,dtype):
        draws=np.array(list(product([0,1],repeat=shape[1])),dtype=dtype)
        assert shape==draws.shape and start==0 and stop==2
        return draws

class Check(unittest.TestCase):
    def test_projection(self):
        y=np.zeros((2,72),int)
        y[0,:3]=[1,2,1]
        self.assertEqual(projection(y,"acd")[0,0],4)
        self.assertEqual(projection(y,"acsa")[0,0],3)
        self.assertTrue(np.array_equal(projection(projection(y,"acsa"),"acd"),projection(y,"acd")))
    def test_votes(self):
        u=np.array([[[.75,.5,.25,0,0,0,0]]])
        self.assertEqual(int(decode(u,u,0)[0,0]),2)
        self.assertEqual(int(decode(u,np.zeros_like(u),.1)[0,0]),1)
        self.assertEqual(choose_weight(u,u,np.array([[2]]))[0],0.)
    def test_grouping(self):
        rows=[row(str(i),f"u{i}") for i in range(100)]
        rows.extend([row("A","Shared!"),row("B","SHARED"),row("B","abc"),row("C","a bc")])
        parts=partition(rows)
        self.assertTrue(any({"A","B","C"}<={r.review for r in p} for p in parts))
    def test_sensitivity(self):
        training=[row("z","Shared",eligible=False)]
        test=[row("a","Shared!"),row("a","clean",1),row("b","valid"),row("c","VALID")]
        _,m=cohorts(training,test)
        self.assertEqual(m["strict"].tolist(),[False,False,True,False])
        self.assertEqual(m["opinion_only"].sum(),1)
    def test_counts(self):
        y=np.array([[2,1],[0,0],[3,0]])
        p=np.array([[3,0],[1,0],[1,1]])
        g=grouped(p,y,np.array([1,0,0]))
        self.assertAlmostEqual(rate(g.sum(axis=0)),50)
        self.assertAlmostEqual(rate(g.sum(axis=0))/100,scores(p,y)["multi"])
        self.assertEqual(describe(p,y)["empty_triggered"],1)
        self.assertEqual(describe(p,y)["extra_fp"],1)
    def test_exact_comparison(self):
        a=np.array([[2,4],[0,2],[1,4],[1,3]])
        b=np.array([[1,4],[1,3],[0,3],[0,1]])
        def delta(x,y):
            return abs(Fraction(*x.sum(axis=0).tolist())-Fraction(*y.sum(axis=0).tolist()))
        extreme=0
        for z in product([0,1],repeat=4):
            flag=np.array(z)[:,None]
            x,y=np.where(flag,a,b),np.where(flag,b,a)
            extreme+=int(delta(x,y)>=delta(a,b))
        self.assertAlmostEqual(swap_p(a,b,Exhaustive(),16),(1+extreme)/17)
    def test_holm(self):
        rows=[{"p":x} for x in (.2,.01,.011)]
        holm(rows)
        self.assertTrue(np.allclose([r["holm8"] for r in rows],[.2,.03,.03]))
    def test_tables(self):
        path=Path(__file__).parent/"results"
        with (path/"metrics.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),24)
        for r in rows:
            total=sum(int(r[k]) for k in ("first_tp","first_fp","extra_tp","extra_fp"))
            self.assertEqual(total,int(r["pred_total"]))
            tp=int(r["first_tp"])+int(r["extra_tp"])
            self.assertAlmostEqual(2*tp/(total+int(r["opinions"])),float(r["multi"]))
        with (path/"contrasts.csv").open() as f:
            diff=list(csv.DictReader(f))
        self.assertEqual(len(diff),24)
        self.assertEqual(sum(bool(r["holm8"]) for r in diff),8)
        for r in diff:
            lookup={x["method"]:float(x["multi"]) for x in rows if x["task"]==r["task"] and x["cohort"]==r["cohort"]}
            self.assertAlmostEqual((lookup[r["first"]]-lookup[r["second"]])*100,float(r["delta_pp"]))

if __name__=="__main__":
    unittest.main()
