import torch
import torch.nn.functional as F

from vit_pytorch.es_vit import MLP, region_loss_fn


def test_region_projection_is_independent_of_other_regions():
    projector = MLP(3, 5, num_layers = 2, hidden_size = 4)
    regions = torch.randn(2, 3, 3)

    expected = projector(regions.flatten(0, 1)).reshape(2, 3, 5)
    torch.testing.assert_close(projector(regions), expected)


def test_region_loss_matches_by_direction_even_when_another_region_is_larger():
    student = torch.tensor([[[1., 0.]]])
    teacher = torch.tensor([[[1., 0.], [6., 8.]]])
    student_logits = torch.tensor([[[3., -3.]]])
    teacher_logits = torch.tensor([[[4., -4.], [-4., 4.]]])

    loss = region_loss_fn(
        teacher_logits,
        student_logits,
        teacher,
        student,
        teacher_temp = 1.,
        student_temp = 1.,
        centers = torch.zeros(1, 2)
    )

    expected = F.cross_entropy(student_logits[:, 0], teacher_logits[:, 0].softmax(dim = -1))
    torch.testing.assert_close(loss, expected)
