import unittest
import numpy as np
from experiments.check_loop import fixture
from src.rsi.evaluator import Config,detect,evaluate
from src.rsi.loop import search
from scipy.signal import argrelmin


class FeedbackTests(unittest.TestCase):
    def test_original_rule(self):
        _,track,fps,_=fixture()[0]
        self.assertEqual(detect(track,fps,Config())[0],
                         sum(sum(5 <= i < len(y)-5 for i in argrelmin(y, order=5)[0]) for y in track[0]))

    def test_unavailable(self):
        a=np.full((2,90),np.nan)
        score,items=evaluate([('missing',(a,a),30,5)],Config())
        self.assertEqual(score,0)
        self.assertIsNone(items[0]['count'])

    def test_replay_and_inheritance(self):
        report=search(fixture())
        self.assertEqual(report,search(fixture()))
        history=report['history']
        self.assertTrue(any(h['accepted'] for h in history))
        self.assertTrue(any(h['reward']<0 for h in history))
        self.assertTrue(any(h['probability']!=history[0]['probability'] for h in history))
        for a,b in zip(history,history[1:]):
            self.assertEqual(b['before'],a['candidate'] if a['accepted'] else a['before'])
            self.assertEqual(b['parent'],a['iteration'] if a['accepted'] else a['parent'])

    def test_fixed_and_transfer(self):
        report=search(fixture(),adaptive=False)
        self.assertTrue(all(h['state']==report['initial_state'] for h in report['history']))
        state=search(fixture())['history'][-1]['state']
        self.assertEqual(search(fixture(),state=state)['initial_state'],state)
