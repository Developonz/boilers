"""AAKR estimator specialization."""

from .kernel import KernelPredictor


class AAKRModel(KernelPredictor):
    """AAKR detector."""

    algorithm = "AAKR"
    kernel_name = "AAKR"


class RobustAAKRModel(AAKRModel):
    """Soft channel penalties; preserve the observed fault in the final residual."""

    algorithm = "AAKRRobust"
