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

def test_vivit_flash_attn_has_no_dropout_in_eval():
    from vit_pytorch import vivit, vivit_with_moss

    video = torch.randn(1, 3, 4, 32, 32)

    for module in (vivit, vivit_with_moss):
        v = module.ViViT(
            image_size = 32,
            image_patch_size = 16,
            frames = 4,
            frame_patch_size = 2,
            num_classes = 10,
            dim = 64,
            spatial_depth = 1,
            temporal_depth = 1,
            heads = 4,
            mlp_dim = 64,
            dropout = 0.5
        ).eval()

        assert torch.allclose(v(video), v(video))
