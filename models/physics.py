"""
Physics model: ResNet + FiLM + physics head.

Adds a third, slightly deeper head that predicts the physical plausibility of
the grasp (torque about the centre of mass, slip margin, gripper aperture fit —
see dataset/geometry.py::physics_score). It is supervised by the consistency
loss, while ranking and region-margin losses shape the semantic head
(see losses/losses.py::PhysicsLoss).
"""

from models.baseline import GraspQualityNet


class ResNetFiLMPhysics(GraspQualityNet):
    """
    Outputs (all pre-sigmoid, [B, 1]):
        logit_cls     semantic correctness
        pred_stab     stability
        pred_physics  physical plausibility
    """
    has_physics = True

    def physics_head_parameters(self):
        return self.physics_head.parameters()
