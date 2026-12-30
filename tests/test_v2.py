"""检查单侧频谱、长缺失、重启与基线一致性。"""
import unittest
import numpy as np
from src.rsi.v2 import periodic, optimize
from src.rsi.loop import search
from experiments.check_loop import fixture


class TestV2(unittest.TestCase):
    def test_single(self):
        x=np.sin(2*np.pi*1.25*np.arange(600)/30)
        t=np.stack([x,x*np.nan])
        self.assertEqual(periodic((t,t),30)['count'],50)
        self.assertIsNone(periodic((np.stack([x,x]),t),30))
        t[0,:350]=np.nan
        self.assertIsNone(periodic((t,t),30))

    def test_frequency_change(self):
        x=np.arange(300)/30
        t=np.stack([np.r_[np.sin(6*x),np.sin(10*x)],np.full(600,np.nan)])
        self.assertIsNone(periodic((t,t),30))

    def test_restarts(self):
        a=np.ones((2,90))
        r=optimize([('sim',(a,a),30,10)],1,{},budget=21)
        self.assertEqual([h['iteration'] for h in r['history'] if h['reset']],[10,20])
        self.assertEqual(r['version'],0)

    def test_control(self):
        a=optimize(fixture(),42,{},False,False)
        b=search(fixture())
        self.assertEqual(a['best'],b['best'])
        self.assertEqual([h['candidate'] for h in a['history']],[h['candidate'] for h in b['history']])
