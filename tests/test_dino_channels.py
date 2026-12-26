import pytest
import torch
from torch import nn

from vit_pytorch import ViT, Dino


@pytest.mark.parametrize(
    'channels, channel_kwargs',
    ((3, {}), (4, dict(image_channels = 4)))
)
def test_dino_initialization_matches_backbone_channels(channels, channel_kwargs):
    torch.manual_seed(0)
    net = ViT(
        image_size = 16,
        patch_size = 4,
        num_classes = 4,
        dim = 8,
        depth = 1,
        heads = 2,
        mlp_dim = 16,
        channels = channels
    )
    learner = Dino(
        net,
        image_size = 16,
        hidden_layer = 'to_latent',
        projection_hidden_size = 16,
        projection_layers = 2,
        num_classes_K = 8,
        augment_fn = nn.Identity(),
        augment_fn2 = nn.Identity(),
        **channel_kwargs
    )

    loss = learner(torch.rand(2, channels, 16, 16))
    loss.backward()
    gradients = [
        parameter.grad for parameter in net.parameters()
        if parameter.grad is not None
    ]

    assert torch.isfinite(loss)
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
