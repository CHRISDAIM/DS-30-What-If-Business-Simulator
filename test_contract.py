import json
from pathlib import Path
import unittest

class PublishedReport(unittest.TestCase):
    def test_machine_readable_evidence(self):
        report=json.loads(Path("docs/results.json").read_text())
        self.assertIn("data_sha256",report)
        for digest in report["data_sha256"].values():
            self.assertRegex(digest,r"^[a-f0-9]{64}$")
        self.assertIn("decision",report)
        self.assertIn("validation",report)
    def test_cost_runner_and_capacity(self):
        from main import evaluate_policy,staffing,FEATURES
        import numpy as np
        self.assertNotIn("registered",FEATURES)
        self.assertEqual(evaluate_policy([100,20],[2,1]),{"total_agent_hours":3,"unserved_demand_proxy":10,"cost_proxy":65.0})
        np.testing.assert_array_equal(staffing([0,45,46]),[1,1,2])
