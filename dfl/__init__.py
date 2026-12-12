"""Decision-focused learning with differentiable convex optimization (cvxpylayers).

Pipeline:  features --prediction layer--> y_hat --decision layer--> z --task cost / recourse--> cost
"""

from .data import DFLDataset, load_csv, load_data, load_npz, save_csv_long, split
from .evaluate import attach_oracle, evaluate_model, evaluate_predictions
from .experiment import run_experiment
from .layers import OptLayer
from .losses import LOSSES, register_loss
from .models import MLP, build_model
from .problems import (
    PROBLEMS,
    AllocationWithTransfers,
    DecisionProblem,
    MeanVariancePortfolio,
    ProblemSpec,
    RecourseSpec,
    ResourceAllocation,
    TwoStageProblem,
    build_problem,
)
from .simulators import SIMULATORS
from .train import pretrain_mse, train_offline, train_online

__all__ = [
    "DFLDataset", "load_csv", "load_data", "load_npz", "save_csv_long", "split",
    "attach_oracle", "evaluate_model", "evaluate_predictions", "run_experiment", "OptLayer",
    "LOSSES", "register_loss", "MLP", "build_model", "PROBLEMS", "AllocationWithTransfers",
    "DecisionProblem", "MeanVariancePortfolio", "ProblemSpec", "RecourseSpec", "ResourceAllocation",
    "TwoStageProblem", "build_problem", "SIMULATORS", "pretrain_mse", "train_offline", "train_online",
]
