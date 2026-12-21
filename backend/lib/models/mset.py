"""MSET estimator specialization."""

from .kernel import KernelPredictor


class MSETModel(KernelPredictor):
    """MSET detector."""

    algorithm = "MSET"
    kernel_name = "MSET"
