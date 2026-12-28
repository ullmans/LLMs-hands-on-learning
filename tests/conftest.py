import sys
from pathlib import Path
import numpy as np

# Ensure project root is importable regardless of how pytest is invoked
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def numerical_gradient(fn, x: np.ndarray, grad_out: np.ndarray | None = None, eps: float = 1e-5) -> np.ndarray:
    """
    Central finite-difference gradient check for NumPy functions.
    Computes dL/dx given scalar loss L = sum(fn(x) * grad_out).
    """
    x = x.astype(np.float64, copy=True)
    y0 = fn(x)
    if grad_out is None:
        assert y0.ndim == 0 or y0.size == 1, "Provide grad_out for non-scalar outputs."
        grad_out = np.ones_like(y0, dtype=np.float64)
    else:
        grad_out = grad_out.astype(np.float64, copy=False)

    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = x[idx]

        x[idx] = orig + eps
        loss_plus = np.sum(fn(x) * grad_out)

        x[idx] = orig - eps
        loss_minus = np.sum(fn(x) * grad_out)

        x[idx] = orig
        grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()

    return grad
