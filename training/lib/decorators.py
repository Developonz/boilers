"""Cross-cutting runtime policies; numerical algorithms remain ordinary methods."""

from functools import wraps

from .threads import numerical_threads


def numerical_job(method):
    """Apply the configured BLAS/native thread limit to the complete job."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with numerical_threads(self.config.get("threads", 2)):
            return method(self, *args, **kwargs)

    return wrapped
