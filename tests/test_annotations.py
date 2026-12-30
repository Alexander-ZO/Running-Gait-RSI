"""仅使用临时目录中的模拟事件，不读取或写入实际人工标注。"""
import tempfile
import unittest
from pathlib import Path
from scripts.annotate import Record, compare, read_csv


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.meta = dict(number='1', sha256='demo', times=[0,33,67,100,133])
        self.record = Record(self.meta, Path(self.tmp.name), 'round1')

    def test_recover_position_and_delete(self):
        r = self.record
        r.index = 2
        r.change('L')
        restored = Record(self.meta, Path(self.tmp.name),'round1')
        self.assertEqual((restored.index, restored.events),(2,{2:'L'}))
        restored.change()
        self.assertFalse(restored.events)
        restored.change(undo=True)
        self.assertEqual(restored.events,{2:'L'})

    def test_one_to_one_pairing(self):
        pairs, pending = compare({1:'L',3:'L',6:'R'},{2:'L',6:'L'})
        self.assertEqual(pairs,[(1,2,'L')])
        self.assertEqual(len(pending),3)

    def test_uncertainty(self):
        r = self.record
        r.change('U')
        r.index = 1
        r.change('X')
        r.export()
        rows = read_csv(r.base.with_suffix('.csv'))
        self.assertEqual([x['confirmed'] for x in rows],['0','1'])
        self.assertEqual(len(compare(r.events,r.events)[1]),4)

    def test_sealed_round_and_blinding(self):
        r = self.record
        r.change('L')
        r.sealed=True
        r.save()
        r.change('R')
        self.assertEqual(r.events,{0:'L'})
        self.assertFalse(Record(self.meta,Path(self.tmp.name),'round2').events)

    def test_mismatched_video(self):
        self.record.save()
        with self.assertRaises(ValueError):
            Record(dict(self.meta,sha256='other'),Path(self.tmp.name),'round1')
