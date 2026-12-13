"""Tests for the pure-Python dense linear algebra."""

from __future__ import annotations

import math
import unittest

from _helpers import ROOT  # noqa: F401  (sets sys.path)

from clinical_nma import linalg


class TestConstructors(unittest.TestCase):
    def test_zeros_square(self):
        self.assertEqual(linalg.zeros(2), [[0.0, 0.0], [0.0, 0.0]])

    def test_zeros_rectangular(self):
        self.assertEqual(linalg.zeros(2, 3), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    def test_identity(self):
        self.assertEqual(linalg.identity(3), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    def test_identity_zero(self):
        self.assertEqual(linalg.identity(0), [])

    def test_diag(self):
        self.assertEqual(linalg.diag([1, 2, 3]), [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])

    def test_diag_empty(self):
        self.assertEqual(linalg.diag([]), [])

    def test_block_diag(self):
        got = linalg.block_diag([[[1.0, 2.0], [3.0, 4.0]], [[5.0]]])
        self.assertEqual(got, [[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [0.0, 0.0, 5.0]])

    def test_block_diag_empty(self):
        self.assertEqual(linalg.block_diag([]), [])

    def test_incidence(self):
        got = linalg.incidence([(0, 1), (0, 2), (1, 2)], 3)
        self.assertEqual(got, [[1.0, -1.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])

    def test_incidence_single(self):
        self.assertEqual(linalg.incidence([(0, 1)], 2), [[1.0, -1.0]])


class TestOperations(unittest.TestCase):
    def test_transpose(self):
        self.assertEqual(linalg.transpose([[1, 2, 3], [4, 5, 6]]), [[1, 4], [2, 5], [3, 6]])

    def test_transpose_square(self):
        self.assertEqual(linalg.transpose([[1, 2], [3, 4]]), [[1, 3], [2, 4]])

    def test_matmul_identity(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        self.assertEqual(linalg.matmul(a, linalg.identity(2)), a)

    def test_matmul_known(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        b = [[5.0, 6.0], [7.0, 8.0]]
        self.assertEqual(linalg.matmul(a, b), [[19.0, 22.0], [43.0, 50.0]])

    def test_matmul_rectangular(self):
        a = [[1.0, 2.0, 3.0]]
        b = [[1.0], [2.0], [3.0]]
        self.assertEqual(linalg.matmul(a, b), [[14.0]])

    def test_matvec(self):
        self.assertEqual(linalg.matvec([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0]), [17.0, 39.0])

    def test_dot(self):
        self.assertEqual(linalg.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0)

    def test_quad_form(self):
        self.assertEqual(linalg.quad_form([1.0, 2.0], [[2.0, 0.0], [0.0, 3.0]]), 14.0)

    def test_trace(self):
        self.assertEqual(linalg.trace([[1.0, 2.0], [3.0, 4.0]]), 5.0)

    def test_trace_empty(self):
        self.assertEqual(linalg.trace([]), 0)


class TestEigen(unittest.TestCase):
    def test_eigh_1x1(self):
        vals, vecs = linalg.eigh([[7.0]])
        self.assertEqual(vals, [7.0])
        self.assertEqual(vecs, [[1.0]])

    def test_eigh_2x2_values(self):
        vals, _ = linalg.eigh([[2.0, 1.0], [1.0, 2.0]])
        self.assertAlmostEqual(vals[0], 3.0, places=12)
        self.assertAlmostEqual(vals[1], 1.0, places=12)

    def test_eigh_descending(self):
        vals, _ = linalg.eigh([[1.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]])
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_eigh_reconstructs(self):
        a = [[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 5.0]]
        vals, vecs = linalg.eigh(a)
        for i in range(3):
            for j in range(3):
                value = sum(vecs[i][k] * vals[k] * vecs[j][k] for k in range(3))
                self.assertAlmostEqual(value, a[i][j], places=11)

    def test_eigh_orthonormal(self):
        _, vecs = linalg.eigh([[2.0, 0.3], [0.3, 1.0]])
        for i in range(2):
            for j in range(2):
                dot = sum(vecs[k][i] * vecs[k][j] for k in range(2))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)

    def test_eigh_sign_deterministic(self):
        a = [[2.0, 0.3], [0.3, 1.0]]
        first = linalg.eigh(a)
        second = linalg.eigh(a)
        self.assertEqual(first, second)

    def test_eigh_empty(self):
        self.assertEqual(linalg.eigh([]), ([], []))


class TestPseudoInverse(unittest.TestCase):
    def test_pinv_symmetric_inverse(self):
        a = [[2.0, 1.0], [1.0, 2.0]]
        prod = linalg.matmul(a, linalg.pinv_symmetric(a))
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, places=12)

    def test_pinv_symmetric_singular(self):
        a = [[1.0, 1.0], [1.0, 1.0]]
        pinv = linalg.pinv_symmetric(a)
        recon = linalg.matmul(linalg.matmul(a, pinv), a)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=12)

    def test_pinv_symmetric_is_symmetric(self):
        pinv = linalg.pinv_symmetric([[1.0, 2.0], [2.0, 4.0]])
        self.assertEqual(pinv[0][1], pinv[1][0])

    def test_pinv_symmetric_zero(self):
        self.assertEqual(linalg.pinv_symmetric([[0.0, 0.0], [0.0, 0.0]]), [[0.0, 0.0], [0.0, 0.0]])

    def test_pinv_symmetric_empty(self):
        self.assertEqual(linalg.pinv_symmetric([]), [])

    def test_pinv_general_square(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        recon = linalg.matmul(linalg.matmul(a, linalg.pinv(a)), a)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=10)

    def test_pinv_general_tall(self):
        a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        recon = linalg.matmul(linalg.matmul(a, linalg.pinv(a)), a)
        for i in range(3):
            for j in range(2):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=10)

    def test_pinv_general_wide(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        recon = linalg.matmul(linalg.matmul(a, linalg.pinv(a)), a)
        for i in range(2):
            for j in range(3):
                self.assertAlmostEqual(recon[i][j], a[i][j], places=10)

    def test_pinv_empty(self):
        self.assertEqual(linalg.pinv([]), [])


class TestSVD(unittest.TestCase):
    def test_svd_reconstructs_square(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]]
        u, s, vt = linalg.svd(a)
        for i in range(3):
            for j in range(3):
                value = sum(u[i][k] * s[k] * vt[k][j] for k in range(3))
                self.assertAlmostEqual(value, a[i][j], places=10)

    def test_svd_reconstructs_tall(self):
        a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        u, s, vt = linalg.svd(a)
        for i in range(3):
            for j in range(2):
                value = sum(u[i][k] * s[k] * vt[k][j] for k in range(2))
                self.assertAlmostEqual(value, a[i][j], places=10)

    def test_svd_reconstructs_wide(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        u, s, vt = linalg.svd(a)
        for i in range(2):
            for j in range(3):
                value = sum(u[i][k] * s[k] * vt[k][j] for k in range(2))
                self.assertAlmostEqual(value, a[i][j], places=10)

    def test_svd_singular_values_descending(self):
        _, s, _ = linalg.svd([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(s, sorted(s, reverse=True))

    def test_svd_singular_values_known(self):
        _, s, _ = linalg.svd([[3.0, 0.0], [0.0, 4.0]])
        self.assertAlmostEqual(s[0], 4.0, places=12)
        self.assertAlmostEqual(s[1], 3.0, places=12)

    def test_svd_empty(self):
        self.assertEqual(linalg.svd([]), ([], [], []))


class TestRank(unittest.TestCase):
    def test_rank_full(self):
        self.assertEqual(linalg.rank([[1.0, 0.0], [0.0, 1.0]]), 2)

    def test_rank_deficient(self):
        self.assertEqual(linalg.rank([[1.0, 2.0], [2.0, 4.0]]), 1)

    def test_rank_zero(self):
        self.assertEqual(linalg.rank([[0.0, 0.0], [0.0, 0.0]]), 0)

    def test_rank_empty(self):
        self.assertEqual(linalg.rank([]), 0)


if __name__ == "__main__":
    unittest.main()
