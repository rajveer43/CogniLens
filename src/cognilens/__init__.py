"""CogniLens: Exploring the Hidden Mechanics of Intelligence."""

from cognilens.benchmarks import WorkspaceBench
from cognilens.interventions import CausalIntervention
from cognilens.lenses import LensSuite, NotFittedError
from cognilens.models import CogniModel, UnsupportedArchitectureError
from cognilens.version import __version__

__all__ = ["CausalIntervention", "CogniModel", "LensSuite", "NotFittedError", "UnsupportedArchitectureError",
           "WorkspaceBench", "__version__"]
