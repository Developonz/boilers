"""AAKR estimator specialization."""

from .kernel import KernelPredictor


class AAKRModel(KernelPredictor):
    """AAKR detector."""

    algorithm = "AAKR"
    kernel_name = "AAKR"
