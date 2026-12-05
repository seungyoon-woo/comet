"""Core modules for continual learning."""

from .teacher import TeacherModel, TrainableTeacherModel
from .student import StudentModel
from .knowledge_distillation import KnowledgeDistillationManager

# MoE components that are actually available
from .moe import (
    EfficientNetFeatureExtractor,
    AutoencoderGatingNetwork,
    ExpertManager,
    MixtureOfExpertsModel,
)

__all__ = [
    # Core models
    "TeacherModel",
    "TrainableTeacherModel",
    "StudentModel",
    "KnowledgeDistillationManager",
    # MoE components
    "EfficientNetFeatureExtractor",
    "AutoencoderGatingNetwork",
    "ExpertManager",
    "MixtureOfExpertsModel",
]
