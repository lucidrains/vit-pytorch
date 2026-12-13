import torch
from vit_pytorch import SimpleViT, ViT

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


def test_simple_vit_single_frequency():
    model = SimpleViT(
        image_size = 8,
        patch_size = 4,
        num_classes = 2,
        dim = 4,
        depth = 1,
        heads = 1,
        mlp_dim = 8
    )

    logits = model(torch.randn(1, 3, 8, 8))
    assert torch.isfinite(logits).all()
