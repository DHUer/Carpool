import unittest
from itertools import combinations

import numpy as np

from allocation import audit
from qa import evaluate, select


class AllocationTest(unittest.TestCase):
    def test_optimum(self):
        rng = np.random.default_rng(11)
        for s in [np.zeros((8,9)), np.ones((8,9))]+[rng.integers(0,8,(8,9)) for _ in range(25)]:
            scale = np.maximum(np.sort(s)[:,-4:].sum(1,keepdims=True),1e-12)
            u = s/scale
            for cap in range(4,10):
                best = max(np.sort(u[:,idx])[:,-4:].sum()/8 for idx in combinations(range(9),cap))
                greedy, pooled, metrics = audit(s,cap)
                self.assertLessEqual(len(np.unique(greedy)),cap)
                self.assertLessEqual(best,metrics["upper"]+1e-10)
                self.assertLessEqual(metrics["greedy"],best+1e-10)
                self.assertGreaterEqual(metrics["greedy"]+1e-10,best*(1-(1-1/cap)**cap))
                if cap==4:
                    self.assertAlmostEqual(best,metrics["greedy"])
                if cap==9:
                    self.assertAlmostEqual(best,metrics["greedy"])

    def test_zero_and_duplicate_scores(self):
        for s in (np.zeros((8,9)),np.ones((8,9))):
            for row in select(s,8):
                self.assertEqual(len(set(row)),4)

    def test_answers(self):
        self.assertEqual(evaluate("The Red Sea!",["red sea"]),(1,1))
        self.assertEqual(evaluate("red red",["red sea"]),(0,.5))
        self.assertEqual(evaluate("",["North","South"]),(0,0))


if __name__=="__main__":
    unittest.main()
