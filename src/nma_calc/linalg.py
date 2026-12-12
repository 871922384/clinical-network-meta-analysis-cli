"""Small dense linear algebra in pure Python (standard library only).

The numerical routines are intentionally conservative: symmetric
eigendecomposition by cyclic Jacobi rotations, SVD by one-sided Jacobi
rotations, and Moore-Penrose pseudoinverses built on top of them.  The
matrices used by graph-theoretical network meta-analysis are tiny (K x K
Laplacians and block-diagonal covariance matrices), so a self-contained
implementation is faster to audit than a compiled dependency.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Matrix = list[list[float]]
Vector = list[float]


def zeros(n: int, m: int | None = None) -> Matrix:
    m = n if m is None else m
    return [[0.0] * m for _ in range(n)]


def identity(n: int) -> Matrix:
    out = zeros(n)
    for i in range(n):
        out[i][i] = 1.0
    return out


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    return [list(col) for col in zip(*a)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def matvec(a: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def quad_form(v: Sequence[float], a: Sequence[Sequence[float]]) -> float:
    return dot(v, matvec(a, v))


def trace(a: Sequence[Sequence[float]]) -> float:
    return sum(a[i][i] for i in range(len(a)))


def jacobi_eigh(
    a: Sequence[Sequence[float]], tol: float = 1e-15, max_sweeps: int = 100
) -> tuple[Vector, Matrix]:
    """Eigenvalues (descending) and eigenvectors (columns) of a symmetric matrix."""
    n = len(a)
    if n == 0:
        return [], []
    work = [list(row) for row in a]
    vecs = identity(n)
    scale = max(1.0, max(abs(work[i][j]) for i in range(n) for j in range(n)))

    for _ in range(max_sweeps):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off += work[p][q] * work[p][q]
        if math.sqrt(off) <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = work[p][q]
                if abs(apq) <= 1e-300:
                    continue
                theta = (work[q][q] - work[p][p]) / (2.0 * apq)
                if theta >= 0.0:
                    t = 1.0 / (theta + math.sqrt(1.0 + theta * theta))
                else:
                    t = -1.0 / (-theta + math.sqrt(1.0 + theta * theta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                # Rotate columns/rows p and q of the working matrix.
                for k in range(n):
                    akp = work[k][p]
                    akq = work[k][q]
                    work[k][p] = c * akp - s * akq
                    work[k][q] = s * akp + c * akq
                for k in range(n):
                    apk = work[p][k]
                    aqk = work[q][k]
                    work[p][k] = c * apk - s * aqk
                    work[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp = vecs[k][p]
                    vkq = vecs[k][q]
                    vecs[k][p] = c * vkp - s * vkq
                    vecs[k][q] = s * vkp + c * vkq

    vals = [work[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: vals[i], reverse=True)
    values = [vals[i] for i in order]
    vectors = [[vecs[r][i] for i in order] for r in range(n)]
    # Fix the sign of each eigenvector deterministically (largest component positive).
    for j in range(n):
        col = [vectors[i][j] for i in range(n)]
        pivot = max(range(n), key=lambda i: abs(col[i]))
        if col[pivot] < 0:
            for i in range(n):
                vectors[i][j] = -vectors[i][j]
    return values, vectors


def eigh(a: Sequence[Sequence[float]], tol: float = 1e-15, max_sweeps: int = 100) -> tuple[Vector, Matrix]:
    """Alias for :func:`jacobi_eigh`."""
    return jacobi_eigh(a, tol=tol, max_sweeps=max_sweeps)


def pinv_symmetric(a: Sequence[Sequence[float]], rcond: float = 1e-12) -> Matrix:
    """Moore-Penrose pseudoinverse of a symmetric positive-semidefinite matrix."""
    n = len(a)
    if n == 0:
        return []
    values, vectors = jacobi_eigh(a)
    vmax = max((abs(v) for v in values), default=0.0)
    cutoff = rcond * vmax if vmax > 0.0 else 0.0
    inv = [0.0 if abs(v) <= cutoff else 1.0 / v for v in values]
    out = zeros(n)
    for r in range(n):
        for c in range(n):
            out[r][c] = sum(inv[k] * vectors[r][k] * vectors[c][k] for k in range(n))
    # Enforce exact symmetry (round-off can leave 1-ulp asymmetries).
    for r in range(n):
        for c in range(r + 1, n):
            m = 0.5 * (out[r][c] + out[c][r])
            out[r][c] = m
            out[c][r] = m
    return out


def svd(a: Sequence[Sequence[float]], tol: float = 1e-15, max_sweeps: int = 100):
    """One-sided Jacobi SVD: returns (u, s, vt) with a = u diag(s) vt."""
    rows = len(a)
    cols = len(a[0]) if rows else 0
    if rows == 0 or cols == 0:
        return [], [], []

    transposed = rows < cols
    u = [list(row) for row in (transpose(a) if transposed else a)]
    n = len(u[0])
    v = identity(n)
    scale = max(1e-300, max(abs(x) for row in u for x in row))

    for _ in range(max_sweeps):
        converged = True
        for i in range(n - 1):
            for j in range(i + 1, n):
                alpha = sum(u[k][i] * u[k][i] for k in range(len(u)))
                beta = sum(u[k][j] * u[k][j] for k in range(len(u)))
                gamma = sum(u[k][i] * u[k][j] for k in range(len(u)))
                if abs(gamma) <= tol * math.sqrt(alpha * beta) or beta == 0.0:
                    continue
                converged = False
                zeta = (beta - alpha) / (2.0 * gamma)
                if zeta >= 0.0:
                    t = 1.0 / (zeta + math.sqrt(1.0 + zeta * zeta))
                else:
                    t = -1.0 / (-zeta + math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                for k in range(len(u)):
                    uki = u[k][i]
                    ukj = u[k][j]
                    u[k][i] = c * uki - s * ukj
                    u[k][j] = s * uki + c * ukj
                for k in range(n):
                    vki = v[k][i]
                    vkj = v[k][j]
                    v[k][i] = c * vki - s * vkj
                    v[k][j] = s * vki + c * vkj
        if converged:
            break

    norms = [math.sqrt(sum(u[k][i] * u[k][i] for k in range(len(u)))) for i in range(n)]
    order = sorted(range(n), key=lambda i: norms[i], reverse=True)
    sing = [norms[i] for i in order]
    u_sorted = [[(u[k][i] / norms[i] if norms[i] > scale * 1e-15 else 0.0) for i in order] for k in range(len(u))]
    v_sorted = [[v[k][i] for i in order] for k in range(n)]
    if transposed:
        return v_sorted, sing, transpose(u_sorted)
    return u_sorted, sing, transpose(v_sorted)


def rank(a: Sequence[Sequence[float]], tol: float = 1e-10) -> int:
    if not a or not a[0]:
        return 0
    _, s, _ = svd(a)
    if not s:
        return 0
    cutoff = tol * max(s)
    return sum(1 for x in s if x > cutoff)


def pinv(a: Sequence[Sequence[float]], rcond: float = 1e-12) -> Matrix:
    """General Moore-Penrose pseudoinverse via SVD."""
    rows = len(a)
    cols = len(a[0]) if rows else 0
    if rows == 0 or cols == 0:
        return zeros(cols, rows)
    u, s, vt = svd(a)
    smax = max(s, default=0.0)
    cutoff = rcond * smax if smax > 0.0 else 0.0
    sinv = [1.0 / x if x > cutoff else 0.0 for x in s]
    # pinv = V diag(sinv) U^T
    v = transpose(vt)
    out = zeros(cols, rows)
    for i in range(cols):
        for j in range(rows):
            out[i][j] = sum(v[i][k] * sinv[k] * u[j][k] for k in range(len(s)))
    return out


def diag(values: Iterable[float]) -> Matrix:
    vals = list(values)
    out = zeros(len(vals))
    for i, value in enumerate(vals):
        out[i][i] = value
    return out


def block_diag(blocks: Sequence[Sequence[Sequence[float]]]) -> Matrix:
    total = sum(len(b) for b in blocks)
    out = zeros(total)
    offset = 0
    for b in blocks:
        n = len(b)
        for i in range(n):
            for j in range(n):
                out[offset + i][offset + j] = b[i][j]
        offset += n
    return out


def incidence(pairs: Sequence[tuple[int, int]], k: int) -> Matrix:
    """Row incidence matrix: +1 at the first index, -1 at the second."""
    out = zeros(len(pairs), k)
    for r, (i, j) in enumerate(pairs):
        out[r][i] = 1.0
        out[r][j] = -1.0
    return out
