"""Test position rotation against independent application of Qwen2 reference RoPE."""
import unittest

import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding,apply_rotary_pos_emb

from positions import HOLDOUT,rephase
from lengths import TOPICS


class PositionTest(unittest.TestCase):
    def test_positions(self):
        rotary=Qwen2RotaryEmbedding(Qwen2Config(hidden_size=896,num_attention_heads=14,
                                               num_key_value_heads=2,rope_theta=1000000))
        gen=torch.Generator().manual_seed(42)
        keys=torch.randn(8,2,256,64,generator=gen)
        indices=torch.stack([torch.randperm(16384,generator=gen)[:256].sort().values for _ in range(8)])
        dest=torch.arange(256).expand_as(indices)+23
        def rotate(x,positions):
            c,s=rotary(x,positions)
            return apply_rotary_pos_emb(x,x,c,s)[1]
        old=rotate(keys,indices)
        expected=rotate(keys,dest)
        observed=rephase(old[None],dest-indices,rotary.inv_freq)[0]
        torch.testing.assert_close(observed,expected,rtol=0,atol=0.005)
        torch.testing.assert_close(rephase(old.half()[None],dest-indices,rotary.inv_freq)[0].float(),
                                   expected,rtol=0,atol=0.008)
        self.assertTrue(torch.equal(rephase(old[None],dest-dest,rotary.inv_freq)[0],old))

    def test_disjoint(self):
        self.assertFalse(set(TOPICS)&set(HOLDOUT))
        self.assertEqual(set(TOPICS+HOLDOUT),set(range(48)))


if __name__=="__main__":
    unittest.main()
