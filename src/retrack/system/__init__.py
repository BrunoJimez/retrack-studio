"""System introspection: what this machine can actually do."""

from retrack.system.deps import Capability, CapabilityReport, probe_capabilities
from retrack.system.hardware import HardwareProfile, probe_hardware
from retrack.system.model_selector import ModelChoice, ModelPlan, plan_models

__all__ = [
    "Capability",
    "CapabilityReport",
    "HardwareProfile",
    "ModelChoice",
    "ModelPlan",
    "plan_models",
    "probe_capabilities",
    "probe_hardware",
]
