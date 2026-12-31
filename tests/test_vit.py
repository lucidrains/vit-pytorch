import pytest
import torch
from vit_pytorch import ViT
from vit_pytorch.cait import CaiT
from vit_pytorch.xcit import XCiT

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

@pytest.mark.parametrize('model_cls', [CaiT, XCiT])
def test_layer_dropout_disabled_in_eval(model_cls):
    config = dict(
        image_size = 16, patch_size = 8, num_classes = 5, dim = 32,
        depth = 2, cls_depth = 2, heads = 2, dim_head = 16, mlp_dim = 64
    )
    model = model_cls(**config, layer_dropout = 0.5).eval()
    reference = model_cls(**config).eval()
    reference.load_state_dict(model.state_dict())
    img = torch.randn(1, 3, 16, 16)

    rng_state = torch.get_rng_state()
    logits = model(img)
    assert torch.equal(torch.get_rng_state(), rng_state)
    torch.testing.assert_close(logits, reference(img))
