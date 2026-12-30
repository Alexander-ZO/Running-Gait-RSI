import unittest
import numpy as np
from src.rsi.quality import fill_short
from src.rsi.evaluator import evaluate,Config
from experiments.check_loop import fixture,search


class MissingTests(unittest.TestCase):
    def test_no_extrapolation(self):
        y=np.array([[np.nan,1,np.nan,np.nan,4,np.nan,np.nan,np.nan,8,np.nan]])
        actual=fill_short(y,2)
        np.testing.assert_allclose(actual,[[np.nan,1,2,3,4,np.nan,np.nan,np.nan,8,np.nan]])
        self.assertTrue(np.isnan(y[0,2]))

    def test_no_false_zero(self):
        x=np.ones((2,100))
        x[:,30:]=np.nan
        score,details=evaluate([('sim',(x,x),30,4)],Config())
        self.assertIsNone(details[0]['count'])
        self.assertEqual(score,0)

    def test_single_side(self):
        name,(a,b),fps,n=fixture()[0]
        a[1]=np.nan
        _,items=evaluate([(name,(a,b),fps,n)],Config(feature='single'))
        self.assertEqual(items[0]['status'],'asymmetric')
        self.assertIsNotNone(items[0]['count'])

    def test_random_is_independent(self):
        samples=fixture()
        x=search(samples,budget=8,random_search=True)
        y=search([(i,t,f,10) for i,t,f,n in samples],budget=8,random_search=True)
        self.assertEqual([r['candidate'] for r in x['history']],[r['candidate'] for r in y['history']])
