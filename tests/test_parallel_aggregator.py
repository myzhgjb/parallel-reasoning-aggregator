import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from parallel_aggregator import (
    BranchResult, AggregatedResult, Strategy, AggregationError,
    BranchRunner, ParallelBranchRunner, Aggregator,
    DisagreementAnalyzer, AggregationHistory, build_demo_branches,
)


class TestBranchResult(unittest.TestCase):
    def test_confidence_bounds(self):
        with self.assertRaises(ValueError):
            BranchResult("b", "a", 1.5)

    def test_empty_answer_rejected(self):
        with self.assertRaises(ValueError):
            BranchResult("b", "", 0.5)


class TestBranchRunner(unittest.TestCase):
    def test_add_duplicate_rejected(self):
        r = BranchRunner()
        r.add("b", lambda q: ("yes", 0.5, []))
        with self.assertRaises(AggregationError):
            r.add("b", lambda q: ("no", 0.5, []))

    def test_run_produces_results(self):
        results = build_demo_branches().run("good")
        self.assertEqual(len(results), 5)

    def test_parallel_matches_serial(self):
        b = BranchRunner()
        p = ParallelBranchRunner(max_workers=2)
        fn = lambda q: ("approve", 0.8, ["e"])
        b.add("x", fn); p.add("x", fn)
        b.add("y", fn); p.add("y", fn)
        sr = [r.answer for r in b.run("q")]
        pr = [r.answer for r in p.run("q")]
        self.assertEqual(sr, pr)

    def test_parallel_preserves_order(self):
        p = ParallelBranchRunner(max_workers=3)
        p.add("a", lambda q: ("x", 0.5, []))
        p.add("b", lambda q: ("y", 0.5, []))
        ids = [r.branch_id for r in p.run("q")]
        self.assertEqual(ids, ["a", "b"])


class TestAggregator(unittest.TestCase):
    def setUp(self):
        self.results = build_demo_branches().run("good and safe")
        self.agg = Aggregator()

    def test_majority_wins(self):
        out = self.agg.aggregate(self.results, Strategy.MAJORITY)
        self.assertEqual(out.answer, "approve")

    def test_weighted_wins(self):
        out = self.agg.aggregate(self.results, Strategy.WEIGHTED)
        self.assertEqual(out.answer, "approve")

    def test_confidence_strategy(self):
        out = self.agg.aggregate(self.results, Strategy.CONFIDENCE)
        self.assertEqual(out.confidence, 0.85)

    def test_vote_distribution(self):
        out = self.agg.aggregate(self.results, Strategy.MAJORITY)
        self.assertEqual(out.vote_distribution, {"approve": 3, "reject": 2})

    def test_disagreement_warning(self):
        tied = [BranchResult("a", "x", 0.5), BranchResult("b", "y", 0.5),
                BranchResult("c", "z", 0.5)]
        out = self.agg.aggregate(tied, Strategy.MAJORITY)
        self.assertTrue(out.warned)

    def test_empty_results_rejected(self):
        with self.assertRaises(AggregationError):
            self.agg.aggregate([], Strategy.MAJORITY)

    def test_bad_strategy_rejected(self):
        with self.assertRaises(ValueError):
            self.agg.aggregate(self.results, "nonsense")

    def test_confidence_interval(self):
        lo, hi = self.agg.confidence_interval(self.results)
        self.assertLessEqual(lo, hi)


class TestDiagnosisAndHistory(unittest.TestCase):
    def setUp(self):
        self.results = build_demo_branches().run("good")

    def test_entropy_positive(self):
        self.assertGreater(DisagreementAnalyzer().entropy(self.results), 0)

    def test_entropy_unanimous_zero(self):
        unanimous = [BranchResult(str(i), "same", 0.9) for i in range(3)]
        self.assertEqual(DisagreementAnalyzer().entropy(unanimous), 0.0)

    def test_find_outliers(self):
        results = [
            BranchResult("a", "yes", 0.9),
            BranchResult("b", "yes", 0.9),
            BranchResult("c", "no", 0.3),
        ]
        rep = DisagreementAnalyzer().find_outliers(results)
        self.assertEqual(rep.outlier_ids, ["c"])

    def test_history_stability(self):
        h = AggregationHistory()
        out = Aggregator().aggregate(self.results, Strategy.MAJORITY)
        h.record("q1", out); h.record("q2", out)
        self.assertEqual(h.stability(), 1.0)

    def test_history_empty(self):
        h = AggregationHistory()
        self.assertEqual(h.stability(), 0.0)
        self.assertEqual(h.avg_disagreement(), 0.0)


if __name__ == "__main__":
    unittest.main()
