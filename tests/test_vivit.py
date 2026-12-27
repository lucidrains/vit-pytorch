import pytest
import torch

from vit_pytorch import vivit


@pytest.mark.parametrize('variant', ['factorized_encoder', 'factorized_self_attention'])
def test_mean_pool_ignores_padded_frames(variant):
    model = vivit.ViViT(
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


def test_masked_mean_pool_avoids_half_precision_overflow():
    x = torch.full((1, 4096, 1), 16., dtype = torch.float16)
    mask = torch.ones((1, 4096), dtype = torch.bool)

    torch.testing.assert_close(vivit.mean_pool(x, mask), x.mean(dim = 1))
