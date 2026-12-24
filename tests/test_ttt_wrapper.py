import pytest
import torch
from torch import nn

from vit_pytorch.ttt_wrapper import TTTWrapper


@pytest.mark.parametrize('low_rank', (False, True))
def test_ttt_wrapper_preserves_double_precision(low_rank):
    net = nn.Sequential(nn.Linear(4, 8, dtype = torch.float64))
    targets = dict(ttt_low_rank_modules = [('0', 2)]) if low_rank else dict(ttt_modules = '0')
    model = TTTWrapper(net, **targets)

    # Multiple frames exercise the inner loss and gate between predictions.
    x = torch.randn(2, 3, 4, dtype = torch.float64)
    out = model(x)

    assert out.shape == (2, 3, 8)
    assert out.dtype == x.dtype
    assert all(p.dtype == x.dtype for p in model.parameters())

    out.square().mean().backward()
    assert net[0].log_lr_wd.grad is not None
