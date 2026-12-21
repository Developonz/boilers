"""Independent numerical and timing reference; statsmodels is not a runtime dependency."""

from time import perf_counter

import numpy as np
import pandas as pd

from ..models.kernels.aakr import AAKR


def kernelreg_reference(seed=42, rows=80, sensors=3, queries=20, h=0.7):
    from statsmodels.nonparametric.kernel_regression import KernelReg

    rng = np.random.default_rng(seed)
    memory = rng.normal(size=(rows, sensors))
    query = rng.normal(size=(queries, sensors))
    empty = np.empty((rows, 0))
    model = AAKR(memory=rows, h=h, mode="all", linear=False, robust=False).fit(memory, empty, empty)
    start = perf_counter()
    actual, _ = model.predict(query, np.empty((queries, 0)), np.empty((queries, 0)))
    own_seconds = perf_counter() - start
    normalized = ((query - model.xm) / model.xs).astype(np.float32)
    expected = np.empty_like(actual)
    # statsmodels uses exp(-sum(delta²)/(2*bw²)); AAKR uses the MEAN
    # squared distance / h². Match conventions rather than comparing defaults.
    bw = np.repeat(h * np.sqrt(sensors / 2), sensors)
    start = perf_counter()
    for j in range(sensors):
        reference = KernelReg(model.Mx[:, j], model.Mx, "c" * sensors, reg_type="lc", bw=bw)
        prediction, _ = reference.fit(normalized)
        expected[:, j] = prediction * model.xs[j] + model.xm[j]
    return pd.DataFrame(
        [
            dict(
                rows=rows,
                sensors=sensors,
                queries=queries,
                h=h,
                max_absolute_difference=float(np.max(np.abs(actual - expected))),
                own_seconds=own_seconds,
                kernelreg_seconds=perf_counter() - start,
                equivalent=bool(np.allclose(actual, expected, rtol=1e-5, atol=1e-5)),
            )
        ]
    )
