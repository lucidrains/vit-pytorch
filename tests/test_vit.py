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
