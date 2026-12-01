"""Reproducible algebra/numerical checks, not a proof of optical realizability.

The DFT check verifies normalization, complex conjugation and support without
circular-overlap ambiguity: the pupil occupies less than half the grid width.
The continuum impossibility result is proved in the accompanying report.
"""

from pathlib import Path
import json
import platform

import numpy as np
import sympy as sp


def check_gaussian_transform():
    x, xi = sp.symbols("x xi", real=True)
    sigma = sp.symbols("sigma", positive=True)
    # SymPy's convention is integral f(x) exp(-2*pi*i*x*xi) dx.
    f = sp.exp(-x**2 / (2 * sigma**2))
    transformed = sp.fourier_transform(f, x, xi)
    expected = sp.sqrt(2 * sp.pi) * sigma * sp.exp(
        -2 * sp.pi**2 * sigma**2 * xi**2
    )
    residual = sp.simplify(transformed - expected)
    assert residual == 0, residual
    # The 2D Gaussian is the product of two independent 1D factors.
    eta = sp.symbols("eta", real=True)
    result_2d = sp.simplify(transformed * transformed.subs(xi, eta))
    expected_2d = 2 * sp.pi * sigma**2 * sp.exp(
        -2 * sp.pi**2 * sigma**2 * (xi**2 + eta**2)
    )
    assert sp.simplify(result_2d - expected_2d) == 0
    return {"symbolic_residual": str(residual), "transform_2d": str(result_2d)}


def check_complex_pupil():
    rng = np.random.default_rng(20261014)
    n = 128
    dr = 0.17
    v = np.zeros((n, n), dtype=complex)
    yy, xx = np.mgrid[49:58, 61:72]
    keep = ((xx + 2 * yy) % 5) != 0  # asymmetric disconnected samples
    yy, xx = yy[keep], xx[keep]
    vals = rng.normal(size=xx.size) + 1j * rng.normal(size=xx.size)
    v[yy, xx] = vals
    assert np.ptp(xx) < n // 2 and np.ptp(yy) < n // 2

    # Direct pairwise linear autocorrelation, with lag = second - first.
    # Only the array index is reduced modulo n; physical lag is unambiguous.
    dy = yy[None, :] - yy[:, None]
    dx = xx[None, :] - xx[:, None]
    products = vals[:, None] * np.conj(vals[None, :]) * dr**2
    corr = np.zeros((n, n), dtype=complex)
    support = np.zeros((n, n), dtype=bool)
    np.add.at(corr, (dy.ravel() % n, dx.ravel() % n), products.ravel())
    support[dy.ravel() % n, dx.ravel() % n] = True
    pupil_power = float(np.sum(np.abs(v) ** 2) * dr**2)
    checks = []
    for s in (0.37, 1.0, 2.4):
        dX = s / (n * dr)
        U = dr**2 / s * np.fft.fft2(v)
        intensity = np.abs(U) ** 2
        intensity_transform = dX**2 * np.fft.fft2(intensity)
        output_power = float(np.sum(intensity) * dX**2)
        relative_corr_error = float(
            np.max(np.abs(intensity_transform - corr)) / pupil_power
        )
        outside_support_residual = float(
            np.max(np.abs(intensity_transform[~support])) / pupil_power
        )
        parseval_error = abs(output_power / pupil_power - 1.0)
        wrong_sign_error = float(
            np.max(np.abs(intensity_transform - np.conj(corr))) / pupil_power
        )
        assert relative_corr_error < 1e-12
        assert outside_support_residual < 1e-12
        assert parseval_error < 1e-12
        assert wrong_sign_error > 1e-3  # complex pupil actually detects the sign
        checks.append({
            "s": s,
            "relative_autocorrelation_error": relative_corr_error,
            "relative_support_leakage": outside_support_residual,
            "relative_parseval_error": parseval_error,
            "error_if_conjugation_sign_reversed": wrong_sign_error,
        })
    return checks


def check_unitary_construction():
    rng = np.random.default_rng(718)
    n = 19
    g = rng.normal(size=n) + 1j * rng.normal(size=n)
    g /= np.linalg.norm(g)
    T = rng.uniform(0.02, 1.0, size=n)
    psi = np.sqrt(T / T.sum())

    # Each orthonormal basis starts with its prescribed unit vector.
    def complete(first):
        basis = [first.astype(complex)]
        for e in np.eye(n, dtype=complex):
            q = e.copy()
            for _ in range(2):
                for b in basis:
                    q -= b * np.vdot(b, q)
            if np.linalg.norm(q) > 1e-10:
                basis.append(q / np.linalg.norm(q))
            if len(basis) == n:
                break
        return np.column_stack(basis)

    V = complete(psi) @ complete(g).conj().T
    unitary_error = float(np.linalg.norm(V.conj().T @ V - np.eye(n)))
    mapping_error = float(np.linalg.norm(V @ g - psi))
    shape_errors = []
    for alpha in (0.4 + 0.7j, -2.0j, 1.3):
        out = V @ (alpha * g)
        p = np.abs(out) ** 2 / np.sum(np.abs(out) ** 2)
        shape_errors.append(float(np.sum(np.abs(p - T / T.sum()))))
    assert unitary_error < 1e-12
    assert mapping_error < 1e-12
    assert max(shape_errors) < 1e-12
    return {
        "unitarity_frobenius_error": unitary_error,
        "mapping_l2_error": mapping_error,
        "max_normalized_shape_l1_error": max(shape_errors),
        "scope": "finite-dimensional algebra only; no physical synthesis claim",
    }


def main():
    results = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sympy": sp.__version__,
        "gaussian_symbolic_check": check_gaussian_transform(),
        "complex_pupil_dft_checks": check_complex_pupil(),
        "common_unitary_check": check_unitary_construction(),
        "all_checks_passed": True,
        "limitation": (
            "These checks verify formulas and finite-dimensional consistency. "
            "They do not prove continuum nonexistence, analytic continuation, "
            "compactness, or optical implementability."
        ),
    }
    destination = Path(__file__).with_name("verification_results.json")
    destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
