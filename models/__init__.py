from models.baseline import GraspQualityNet, ResNetFiLM, SharedBackbone
from models.physics import ResNetFiLMPhysics

MODEL_TYPES = ("baseline", "physics")


def build_model(cfg: dict, model_type: str, pretrained: bool | None = None):
    """Factory. `pretrained=False` skips the ImageNet download (e.g. before loading a checkpoint)."""
    if model_type == "baseline":
        return ResNetFiLM(cfg, pretrained)
    if model_type == "physics":
        return ResNetFiLMPhysics(cfg, pretrained)
    raise ValueError(f"Unknown model type {model_type!r}; expected one of {MODEL_TYPES}")


__all__ = ["GraspQualityNet", "ResNetFiLM", "ResNetFiLMPhysics", "SharedBackbone",
           "build_model", "MODEL_TYPES"]
