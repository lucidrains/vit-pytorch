import pytest
import torch

from vit_pytorch.sep_vit import DSSA, SepViT


@pytest.mark.parametrize('window_size, expected', [(2, [2, 2]), ((4, 2), [4, 2])])
def test_sepvit_window_size(window_size, expected):
    model = SepViT(num_classes = 5, dim = 8, depth = (1, 1), heads = (1, 2), window_size = window_size)

    logits = model(torch.randn(1, 3, 32, 32))

    assert logits.shape == (1, 5)
    assert [layer.window_size for layer in model.modules() if isinstance(layer, DSSA)] == expected


def test_sepvit_dim_head():
    model = SepViT(num_classes = 5, dim = 8, depth = (1, 1), heads = (1, 2), dim_head = 8)

    qkv_widths = [layer.to_qkv.out_channels for layer in model.modules() if isinstance(layer, DSSA)]
    assert qkv_widths == [3 * 1 * 8, 3 * 2 * 8]
