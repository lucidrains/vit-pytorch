import pytest
import torch

from vit_pytorch.crossformer import Attention

@pytest.mark.parametrize('window_size', (1, 2, 7))
def test_position_bias_uses_relative_offsets(window_size):
    attn = Attention(dim = 32, attn_type = 'short', window_size = window_size)

    # record the offsets that are given to the position bias network

    offsets = []
    attn.dpb.register_forward_pre_hook(lambda _, args: offsets.append(args[0]))

    attn(torch.randn(1, 32, window_size, window_size))

    # the bias between tokens i and j has to come from the offset between i and j

    coords = torch.cartesian_prod(torch.arange(window_size), torch.arange(window_size))
    expected = coords[:, None] - coords[None, :]

    assert torch.equal(offsets[0][attn.rel_pos_indices], expected.float())
