"""合成轨迹检验，无需私人视频或参考表。"""
import unittest
import numpy as np
from experiments.check_loop import fixture
from src.rsi.v3 import search_v3,utility


class TestV3(unittest.TestCase):
    def test_replay(self):
        a=search_v3(fixture(),7)
        self.assertEqual(a,search_v3(fixture(),7))
        parent=0
        for h in a['history']:
            self.assertEqual(parent,h['parent'])
            self.assertEqual(h['accepted'],h['reward']>0)
            if h['accepted']:
                parent=h['iteration']
        self.assertEqual(a['version'],parent)

    def test_inheritance(self):
        a=search_v3(fixture(),3,10)
        b=search_v3(fixture(),3,5,state=a['state'])
        self.assertEqual(a['history'][0]['before'],b['history'][0]['before'])
        self.assertEqual(a['state'],search_v3(fixture(),3,10)['state'])
        self.assertNotEqual(a['history'][0]['ucb'],b['history'][0]['ucb'])

    def test_rejection(self):
        x=np.full((2,100),np.nan)
        log=search_v3([('x',(x,x),30,5)],0,12)
        self.assertEqual(log['version'],0)
        self.assertEqual(log['history'][-1]['factor'],2)
        self.assertGreater(np.trace(np.array(log['state']['A']),axis1=1,axis2=2).sum(),35)

    def test_control(self):
        a=search_v3(fixture(),1,learn=False)
        np.testing.assert_allclose(a['state']['b'],0)
        for h in a['history']:
            self.assertEqual(len(set(h['ucb'])),1)
        rows=[dict(coverage=.5,loss=1),dict(coverage=1,loss=0)]
        self.assertLess(utility(rows,True),utility(rows,False))
