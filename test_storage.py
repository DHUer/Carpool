"""Exhaust small access patterns, including duplicates and gap boundaries."""
import itertools
import tempfile
import unittest
import torch
from storage import fetch,plan,runs


class StorageTest(unittest.TestCase):
    def test_optimal_linear_cost(self):
        for length in range(1,8):
            for ids in itertools.combinations(range(7),length):
                for setup in (0,1,2):
                    def cost(spans):
                        return sum(setup+z-a for a,z in spans)
                    best=float("inf")
                    for cuts in itertools.product((False,True),repeat=length-1):
                        spans=[[ids[0],ids[0]+1]]
                        for b,cut in zip(ids[1:],cuts):
                            if cut:
                                spans.append([b,b+1])
                            else:
                                spans[-1][1]=b+1
                        best=min(best,cost(spans))
                    self.assertEqual(cost(runs(ids,setup)),best)

    def test_fetch(self):
        a=torch.arange(8*2*2*2*4*3).reshape(8,2,2,2,4,3).half()
        rows=[[0,3,5],[0,3,7],[3,5,7]]
        with tempfile.TemporaryFile() as f:
            f.write(a.numpy().tobytes())
            f.flush()
            expected=torch.stack([torch.cat([a[i] for i in row],dim=3) for row in rows],dim=2)
            for method in ("dense","private","bridge","union"):
                spans,index=plan(rows,8,method)
                tensor,n,size=fetch(f.fileno(),tuple(a.shape),rows,method,"cpu")
                self.assertTrue(torch.equal(tensor,expected))
                self.assertEqual(n,len(spans))
                self.assertEqual(size,sum(z-start for start,z in spans)*a[0].numel()*2)


if __name__=="__main__":
    unittest.main()
