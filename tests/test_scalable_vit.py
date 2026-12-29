import torch
from vit_pytorch.scalable_vit import (
    FeedForward,
    InteractiveWindowedSelfAttention,
    ScalableSelfAttention,
    Transformer
)

def test_transformer_block_order():
    model = Transformer(dim = 32, depth = 2, heads = 2, iwsa_window_size = 4)

    # record the order in which the blocks run

    order = []

    for module in model.modules():
        if isinstance(module, (ScalableSelfAttention, InteractiveWindowedSelfAttention, FeedForward)):
            module.register_forward_hook(lambda m, *_: order.append(type(m).__name__))

    fmap = torch.randn(1, 32, 8, 8)
    assert model(fmap).shape == fmap.shape

    # each attention should be followed by a feedforward

    block = ['ScalableSelfAttention', 'FeedForward', 'InteractiveWindowedSelfAttention', 'FeedForward']
    assert order == block * 2
