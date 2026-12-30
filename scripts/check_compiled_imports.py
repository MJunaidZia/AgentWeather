"""Smoke-test compiled scientific/ML imports individually for Windows Application Control checks.

Prints a concise OK / MISSING / BLOCKED table (each import isolated in its own try/except).
Never modifies system settings or imports secrets.
"""

from __future__ import annotations

import importlib
from typing import Callable


def _run_check(label: str, fn: Callable[[], str]) -> tuple[str, str, str]:
    try:
        detail = fn()
        return label, "OK", detail
    except ModuleNotFoundError as exc:
        return label, "MISSING", f"{exc.name}"
    except ImportError as exc:
        msg = str(exc)
        status = "BLOCKED" if ("Application Control" in msg or "DLL load failed" in msg) else "FAIL"
        return label, status, msg.splitlines()[0][:110]
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        status = "BLOCKED" if ("Application Control" in msg or "DLL load failed" in msg) else "FAIL"
        return label, status, f"{type(exc).__name__}: {msg.splitlines()[0][:95]}"


def _imp(mod_name: str, attrs: tuple[str, ...] = ()) -> Callable[[], str]:
    def _fn() -> str:
        mod = importlib.import_module(mod_name)
        for a in attrs:
            getattr(mod, a)
        ver = getattr(mod, "__version__", "")
        return ver or (",".join(attrs) if attrs else "imported")

    return _fn


def _check_scipy_linalg() -> str:
    import numpy as np
    import scipy.linalg as la

    x = la.solve(np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0]))
    return f"solve_ok={round(float(x[0]), 2)}"


def _check_scipy_stats() -> str:
    import scipy.stats as st

    return f"norm_cdf={round(float(st.norm.cdf(0.0)), 2)}"


def _check_scipy_optimize() -> str:
    import scipy.optimize as opt

    res = opt.minimize(lambda x: (x[0] - 2.0) ** 2, [0.0])
    return f"min_x={round(float(res.x[0]), 2)}"


def _check_scipy_sparse() -> str:
    import numpy as np
    import scipy.sparse as sp

    m = sp.csr_matrix(np.eye(3))
    return f"nnz={m.nnz}"


def _check_scipy_signal() -> str:
    import scipy.signal as sig

    return f"convolve={sig.convolve([1, 2], [1, 1]).tolist()}"


def _check_scipy_special() -> str:
    import scipy.special as spec

    return f"erf0={round(float(spec.erf(0.0)), 2)}"


def _check_statsmodels() -> str:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import acf, adfuller, pacf
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    _ = (SARIMAX, adfuller, acf, pacf, seasonal_decompose)
    import statsmodels

    return f"v{statsmodels.__version__} (SARIMAX,adfuller,acf,pacf,decomp)"


def _check_sklearn() -> str:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    _ = (Ridge, RandomForestRegressor, StandardScaler)
    import sklearn

    return f"v{sklearn.__version__} (Ridge,RF,Scaler)"


def _check_torch() -> str:
    import torch

    t = torch.zeros(2, 2) + 1.0
    return f"v{torch.__version__} sum={float(t.sum())}"


def main() -> int:
    checks: list[tuple[str, Callable[[], str]]] = [
        ("scipy.linalg", _check_scipy_linalg),
        ("scipy.stats", _check_scipy_stats),
        ("scipy.optimize", _check_scipy_optimize),
        ("scipy.sparse", _check_scipy_sparse),
        ("scipy.signal", _check_scipy_signal),
        ("scipy.special", _check_scipy_special),
        ("statsmodels", _check_statsmodels),
        ("scikit-learn", _check_sklearn),
        ("torch (CPU)", _check_torch),
        ("shap", _imp("shap", ("Explainer", "TreeExplainer"))),
        ("lime", _imp("lime.lime_tabular", ("LimeTabularExplainer",))),
    ]
    rows = [_run_check(name, fn) for name, fn in checks]
    print(f"{'Library':<16} {'Status':<8} Detail")
    print("-" * 78)
    for name, status, detail in rows:
        print(f"{name:<16} {status:<8} {detail}")
    blocked = sum(1 for _, s, _ in rows if s in {"BLOCKED", "FAIL"})
    missing = sum(1 for _, s, _ in rows if s == "MISSING")
    print("-" * 78)
    print(f"Summary: {len(rows) - blocked - missing}/{len(rows)} OK, {blocked} BLOCKED/FAIL, {missing} MISSING")
    return 0 if blocked == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
