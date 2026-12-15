import unittest

import bench


class BenchTests(unittest.TestCase):
    def test_reports_sane_numbers(self):
        result = bench.run(n=20)
        self.assertEqual(result["requests"], 20)
        self.assertEqual(result["rows"], 1200)
        self.assertGreater(result["train_ms"], 0)
        self.assertLessEqual(result["p50_ms"], result["p95_ms"])
        self.assertGreater(result["per_second"], 0)

    def test_a_single_analysis_is_fast_enough_for_a_request(self):
        # generous ceiling so slow CI machines do not flake; real numbers are far lower
        self.assertLess(bench.run(n=20)["p95_ms"], 250)


if __name__ == "__main__":
    unittest.main()
