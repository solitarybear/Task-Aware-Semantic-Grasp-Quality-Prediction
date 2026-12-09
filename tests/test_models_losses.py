import pytest
import torch

from losses.losses import (BaselineLoss, PhysicsLoss, build_loss, ranking_loss,
                           region_margin_loss)
from models import build_model
from models.film import FiLM, GraspPointEncoder


def _batch(B, size, n_tasks=2):
    return (torch.randn(B, 3, size, size), torch.randint(0, n_tasks, (B,)),
            torch.rand(B, 2) * 2 - 1)


def test_film_starts_as_identity():
    film = FiLM(8, 16)
    f = torch.randn(4, 16)
    t = torch.randn(4, 8)
    assert torch.allclose(film(f, t), f)


def test_point_encoder_shapes():
    enc = GraspPointEncoder(2, 32, num_freqs=4)
    assert enc(torch.rand(5, 2)).shape == (5, 32)


@pytest.mark.parametrize("model_type", ["baseline", "physics"])
@pytest.mark.parametrize("local", [True, False])
def test_forward_and_predict_shapes(cfg, model_type, local):
    cfg["model"]["local_features"] = local
    model = build_model(cfg, model_type)
    size = cfg["dataset"]["image_size"]
    out = model(*_batch(3, size))
    assert out["logit_cls"].shape == (3, 1)
    assert out["pred_stab"].shape == (3, 1)
    assert ("pred_physics" in out) == (model_type == "physics")
    p = model.predict(*_batch(1, size))          # batch of one must not collapse to a scalar
    assert p["p_cls"].shape == (1,)
    assert torch.all((p["p_cls"] >= 0) & (p["p_cls"] <= 1))


def test_local_features_depend_on_grasp_point(cfg):
    """Moving the grasp point over a different image area must change the output."""
    cfg["model"]["local_features"] = True
    model = build_model(cfg, "baseline").eval()
    size = cfg["dataset"]["image_size"]
    img = torch.zeros(1, 3, size, size)
    img[..., :, : size // 2] = 3.0
    t = torch.tensor([0])
    a = model(img, t, torch.tensor([[-0.5, 0.0]]))["logit_cls"]
    b = model(img, t, torch.tensor([[0.5, 0.0]]))["logit_cls"]
    assert not torch.allclose(a, b)


def test_task_conditioning_changes_output_after_training_step(cfg):
    model = build_model(cfg, "baseline")
    size = cfg["dataset"]["image_size"]
    img, _, pt = _batch(4, size)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    loss_fn = BaselineLoss(0.5)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    for _ in range(3):
        out = model(img, torch.tensor([0, 1, 0, 1]), pt)
        loss, _ = loss_fn(out, {"label": labels, "stability": torch.rand(4)})
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    a = model(img[:1], torch.tensor([0]), pt[:1])["logit_cls"]
    b = model(img[:1], torch.tensor([1]), pt[:1])["logit_cls"]
    assert not torch.allclose(a, b)


def test_freeze_backbone_freezes_weights_and_batchnorm(cfg):
    model = build_model(cfg, "baseline")
    model.freeze_backbone()
    model.train()
    assert not any(p.requires_grad for p in model.backbone_parameters())
    bn = model.encoder.stem[1]
    assert not bn.training
    before = bn.running_mean.clone()
    model(*_batch(4, cfg["dataset"]["image_size"]))
    assert torch.equal(before, bn.running_mean)
    assert model.cls_head.weight.requires_grad
    model.unfreeze_backbone()
    assert bn.training and all(p.requires_grad for p in model.backbone_parameters())
    # a pretrained backbone keeps its ImageNet BN stats after unfreezing (as if pretrained=True)
    model.encoder._bn_frozen = True
    model.train()
    assert not bn.training and all(p.requires_grad for p in model.backbone_parameters())
    model(*_batch(4, cfg["dataset"]["image_size"]))
    assert torch.equal(before, bn.running_mean)


def test_ranking_loss_edge_cases():
    logits = torch.tensor([[2.0], [-2.0], [0.0]])
    assert ranking_loss(logits[:1], torch.tensor([1.0])).item() == 0.0      # B = 1
    assert ranking_loss(logits, torch.tensor([1.0, 1.0, 1.0])).item() == 0.0  # no pairs
    good = ranking_loss(logits, torch.tensor([1.0, 0.0, 0.0]))
    bad = ranking_loss(logits, torch.tensor([0.0, 1.0, 0.0]))
    assert good.item() < bad.item()
    # normalised by the number of valid pairs, not B²
    assert ranking_loss(torch.tensor([[-5.0], [5.0]]), torch.tensor([1.0, 0.0])).item() == \
        pytest.approx(0.1 + torch.sigmoid(torch.tensor(5.0)).item()
                      - torch.sigmoid(torch.tensor(-5.0)).item(), abs=1e-5)


def test_region_margin_loss():
    assert region_margin_loss(torch.tensor([[5.0], [-5.0]]), torch.tensor([1.0, 0.0])).item() == 0
    assert region_margin_loss(torch.tensor([[-5.0], [5.0]]), torch.tensor([1.0, 0.0])).item() > 0.5


def test_physics_loss_gating(cfg):
    loss_fn = PhysicsLoss(cfg)
    out = {"logit_cls": torch.randn(6, 1), "pred_stab": torch.randn(6, 1),
           "pred_physics": torch.randn(6, 1, requires_grad=True)}
    tgt = {"label": torch.tensor([1., 0., 1., 0., 1., 0.]), "stability": torch.rand(6),
           "physics": torch.rand(6)}
    off, b_off = loss_fn(out, tgt, apply_physics=False)
    on, b_on = loss_fn(out, tgt, apply_physics=True)
    assert b_off["L_physics"] == 0.0 and b_on["L_physics"] > 0.0
    assert on.item() > off.item()
    on.backward()
    assert out["pred_physics"].grad is not None


def test_build_loss(cfg):
    assert isinstance(build_loss(cfg, "baseline"), BaselineLoss)
    assert isinstance(build_loss(cfg, "physics"), PhysicsLoss)
    with pytest.raises(ValueError):
        build_loss(cfg, "nope")
