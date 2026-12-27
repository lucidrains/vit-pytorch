import pytest
import torch

from vit_pytorch.vivit import ViViT


@pytest.mark.parametrize('variant', ['factorized_encoder', 'factorized_self_attention'])
def test_mean_pool_ignores_padded_frames(variant):
    model = ViViT(
        image_size = 8,
        image_patch_size = 4,
        frames = 8,
        frame_patch_size = 2,
        num_classes = 3,
        dim = 16,
        spatial_depth = 1,
        temporal_depth = 1,
        heads = 2,
        dim_head = 8,
        mlp_dim = 32,
        pool = 'mean',
        variant = variant
    ).eval()

    video = torch.randn(2, 3, 8, 8, 8)
    mask = torch.arange(8) < torch.tensor([[4], [6]])

    with torch.no_grad():
        expected = torch.cat((model(video[:1, :, :4]), model(video[1:, :, :6])))
        actual = model(video, mask = mask)

    torch.testing.assert_close(actual, expected)
