import unittest
from unittest.mock import patch
from skillopt.envs.spreadsheet_jev_ctrl.adapter import SpreadsheetJevCtrlAdapter
from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter

class CombinationTests(unittest.TestCase):
    def setup_adapter(self, points):
        def fake_setup(obj,cfg):
            obj.mode=cfg.get('mode','react')
            obj.post_run_gate_factory=obj.pre_write_gate_factory=obj.probe_handler_factory=None
        with patch.object(SpreadsheetBenchAdapter,'setup',fake_setup), patch('skillopt.envs.spreadsheet_jev_ctrl.adapter.JevClient'):
            obj=SpreadsheetJevCtrlAdapter();obj.setup({'points':points,'mode':'react'})
        return obj
    def test_7_8_installs_both_hooks(self):
        a=self.setup_adapter([7,8]);self.assertTrue(callable(a.pre_write_gate_factory));self.assertTrue(callable(a.post_run_gate_factory));self.assertIsNone(a.probe_handler_factory)
    def test_6_8_installs_both_hooks(self):
        a=self.setup_adapter([6,8]);self.assertTrue(callable(a.probe_handler_factory));self.assertTrue(callable(a.post_run_gate_factory));self.assertIsNone(a.pre_write_gate_factory)
    def test_unsupported_6_7_rejected(self):
        with self.assertRaises(ValueError):self.setup_adapter([6,7,8])
