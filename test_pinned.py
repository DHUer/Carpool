"""Exercise the CUDA transfer layout on CPU, with and without overlap."""
import unittest

import torch

from pinned import layout, PATHS, transfer


class PinnedLayout(unittest.TestCase):
    def test_paths(self):
        host = torch.arange(10*2*2*2*4*8).view(10,2,2,2,4,8)
        for rows in ([[0,1,2,3]], [[0,1,2,4],[1,3,4,9],[0,1,2,4]], [[1,2,3,9]]*8):
            ref = torch.stack([torch.cat([host[i] for i in row], dim=3) for row in rows], dim=2)
            for policy in PATHS:
                spans, ix = layout(rows, len(host), policy)
                out = transfer(host, host, torch.full((32, *host.shape[1:]), -1, dtype=host.dtype), (spans, torch.tensor(ix)), policy)
                self.assertTrue(torch.equal(out, ref), policy)
                if policy in ("union", "passive"):
                    self.assertEqual(sum(b-a for a,b in spans), len(set(sum(rows, []))))


if __name__ == "__main__":
    unittest.main()
