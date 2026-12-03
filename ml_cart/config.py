"""Project paths and the configuration of one experiment."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "PythonDemo/Titanic_assignment_data_1.csv"
RESULTS_VERSION = "contract-v2"
DEFAULT_RESULTS = PROJECT_ROOT / "results/Titanic_assignment_data_1" / RESULTS_VERSION


@dataclass(frozen=True)
class TrialConfig:
    max_depth: int
    min_samples_split: int
    inner_seed: int
    outer_seed: int = 10
    model_seed: int = 4
    test_size: float = 0.2
    validation_size: float = 0.2
    criterion: str = "gini"
