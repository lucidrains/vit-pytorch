import pytest
import torch
from vit_pytorch import ViT

def test_vit():
    v = ViT(
        image_size = 256,
        patch_size = 32,
        num_classes = 1000,
        dim = 1024,
        depth = 6,
        heads = 16,
        mlp_dim = 2048,
        dropout = 0.1,
        emb_dropout = 0.1
    )

    img = torch.randn(1, 3, 256, 256)

    preds = v(img)
    assert preds.shape == (1, 1000), 'correct logits outputted'

def test_navit_grouping_counts_the_last_patch_after_token_dropout():
    from vit_pytorch.na_vit import group_images_by_max_seq_len

    images = [torch.randn(3, 16, 16) for _ in range(5)]
    groups = group_images_by_max_seq_len(
        images, patch_size = 16, calc_token_dropout = 0.1, max_seq_len = 2
    )

    assert [len(group) for group in groups] == [2, 2, 1]

def test_xcit_layer_scale_init_follows_depth():
    from vit_pytorch.xcit import LayerScale

    scales = [LayerScale(4, torch.nn.Identity(), depth = depth).scale[0].item() for depth in (18, 19, 24, 25)]
    assert torch.allclose(torch.tensor(scales), torch.tensor([0.1, 1e-5, 1e-5, 1e-6]))

@pytest.mark.parametrize('is_3d', (False, True))
def test_nested_navit_defaults_to_no_token_dropout(is_3d):
    if is_3d:
        from vit_pytorch.na_vit_nested_tensor_3d import NaViT
        inputs = [torch.randn(3, 4, 16, 16), torch.randn(3, 2, 8, 16)]
        kwargs = dict(max_frames = 4, frame_patch_size = 2)
    else:
        from vit_pytorch.na_vit_nested_tensor import NaViT
        inputs = [torch.randn(3, 16, 16), torch.randn(3, 8, 16)]
        kwargs = {}

    model = NaViT(
        image_size = 16, patch_size = 4, num_classes = 3,
        dim = 16, depth = 1, heads = 2, dim_head = 8, mlp_dim = 32, **kwargs
    )

    logits = model(inputs)
    model.token_dropout_prob = 0.
    torch.testing.assert_close(logits, model(inputs))
