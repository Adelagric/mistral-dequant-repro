"""Tests pinning the bug and the fix. Stdlib unittest only.

    python3 -m unittest test_repro.py
"""

import unittest

import numpy as np

from repro import unpack_buggy, unpack_fixed, cosine


# bits = 1 0 1 1 0 0 1 0
PACKED = np.array([[0b10110010]], dtype=np.uint8)
C = 8

# complementary pair
A = np.array([[0b10110010]], dtype=np.uint8)
B = np.array([[0b01001101]], dtype=np.uint8)


class TestDequantBug(unittest.TestCase):
    def test_buggy_leaks_255(self):
        """The buggy unpack returns 255.0 where it should return -1.0."""
        out = unpack_buggy(PACKED, C).ravel()
        self.assertIn(255.0, out.tolist())
        # and it never produces the -1.0 the docstring promises
        self.assertNotIn(-1.0, out.tolist())

    def test_fixed_is_plus_minus_one(self):
        """The fixed unpack returns only values in {-1.0, +1.0}."""
        out = unpack_fixed(PACKED, C).ravel()
        self.assertTrue(set(out.tolist()).issubset({-1.0, 1.0}))

    def test_fixed_recovers_expected_signs(self):
        """Fixed output matches the bit pattern mapped to +/-1."""
        out = unpack_fixed(PACKED, C).ravel().tolist()
        expected = [1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0]
        self.assertEqual(out, expected)

    def test_buggy_cosine_of_complements_is_false_positive(self):
        """Complementary embeddings (true cosine -1) read as ~+0.008."""
        cos = cosine(unpack_buggy(A, C).ravel(), unpack_buggy(B, C).ravel())
        self.assertAlmostEqual(cos, 0.007843, places=5)

    def test_fixed_cosine_of_complements_is_minus_one(self):
        """With the fix, complementary embeddings correctly give -1.0."""
        cos = cosine(unpack_fixed(A, C).ravel(), unpack_fixed(B, C).ravel())
        self.assertAlmostEqual(cos, -1.0, places=9)

    def test_bug_is_dimension_independent(self):
        """The false +0.008 signal holds for a realistic 1024-bit vector."""
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, size=(1, 128), dtype=np.uint8)
        b = (~a).astype(np.uint8)            # bitwise complement
        width = 128 * 8
        cos_buggy = cosine(unpack_buggy(a, width).ravel(),
                           unpack_buggy(b, width).ravel())
        cos_fixed = cosine(unpack_fixed(a, width).ravel(),
                           unpack_fixed(b, width).ravel())
        self.assertAlmostEqual(cos_buggy, 0.007843, places=4)
        self.assertAlmostEqual(cos_fixed, -1.0, places=9)


if __name__ == "__main__":
    unittest.main()
