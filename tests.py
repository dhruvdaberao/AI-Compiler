import unittest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from compiler import pipeline

class TestInputRobustness(unittest.TestCase):
    def test_valid_input(self):
        res = pipeline.run_pipeline("1.0, 2.0, 3.0")
        self.assertFalse(any("ERROR" in log for log in res.logs))
        self.assertIsNotNone(res.baseline_output)

    def test_invalid_tokens(self):
        res = pipeline.run_pipeline("1.0, foo, 3.0")
        self.assertTrue(any("ERROR" in log for log in res.logs))
        # self.assertIn("Could not convert 'foo'", res.logs[-1])
        
    def test_missing_commas(self):
        res = pipeline.run_pipeline("1.0 2.0 3.0")
        # Should raise error for '1.0 2.0 3.0' as one token or handle it
        self.assertTrue(any("ERROR" in log for log in res.logs))
        
    def test_mixed_delimiters(self):
        res = pipeline.run_pipeline("1.0, 2.0 3.0")
        self.assertTrue(any("ERROR" in log for log in res.logs))
        self.assertIn("Invalid token", res.logs[-1])

    def test_empty_input(self):
        res = pipeline.run_pipeline("")
        self.assertTrue(any("ERROR" in log for log in res.logs))

if __name__ == "__main__":
    unittest.main()
