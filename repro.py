"""Minimal reproduction of a uint8-wraparound bug in Mistral cookbook's
binary/ubinary embedding dequantization.

Upstream:
  mistralai/cookbook -> mistral/embeddings/dequantization.ipynb

The dequantization helper unpacks sign bits and maps {0,1} -> {-1,+1} with:

    bits = np.unpackbits(arr, axis=-1)[..., :C]   # dtype is uint8
    return torch.from_numpy(bits * 2 - 1).float()

`bits` is uint8. For a 0-bit, `0 * 2 - 1` underflows in uint8 and wraps to
255 *before* the cast to float. So the function returns values in {1.0, 255.0}
instead of the {-1.0, +1.0} its docstring promises ("values +/-1").

torch only does the float() cast here -- the wrap happens entirely in numpy,
so this pure-numpy repro is faithful and needs no torch.

Run:
    python3 repro.py
"""

import numpy as np


def unpack_buggy(packed, C):
    """Faithful copy of the upstream bug.

    `bits` stays uint8, so `bits * 2 - 1` wraps 0-bits to 255 *before* the
    float cast. Returns values in {1.0, 255.0} -- NOT +/-1.
    """
    arr = np.asarray(packed, dtype=np.uint8)
    bits = np.unpackbits(arr, axis=-1)[..., :C]   # uint8
    out = bits * 2 - 1                              # uint8: 0*2-1 -> 255
    return out.astype(np.float32)                  # cast happens too late


def unpack_fixed(packed, C):
    """One-line fix: widen to a signed dtype before the arithmetic."""
    arr = np.asarray(packed, dtype=np.uint8)
    bits = np.unpackbits(arr, axis=-1)[..., :C]
    out = bits.astype(np.int16) * 2 - 1            # signed: 0*2-1 -> -1
    return out.astype(np.float32)


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    # One packed byte: bits = 1 0 1 1 0 0 1 0
    packed = np.array([[0b10110010]], dtype=np.uint8)
    C = 8

    buggy = unpack_buggy(packed, C).ravel()
    fixed = unpack_fixed(packed, C).ravel()

    print("=" * 64)
    print("Mistral cookbook dequantization: uint8 wraparound repro")
    print("=" * 64)
    print()
    print("Docstring promises: float32 tensor with values +/-1")
    print()
    print(f"  packed byte           : {packed.ravel()[0]:08b}")
    print(f"  unpack_buggy (uint8)  : {buggy}")
    print(f"  unpack_fixed (int16)  : {fixed}")
    print()
    print(f"  buggy values seen     : {sorted(set(buggy.tolist()))}   <-- 255.0 leaked in")
    print(f"  fixed values seen     : {sorted(set(fixed.tolist()))}")
    print()

    # Downstream impact: cosine similarity of two *bitwise-complementary*
    # embeddings. They should be maximally dissimilar -> cosine = -1.0.
    A = np.array([[0b10110010]], dtype=np.uint8)   # 1 0 1 1 0 0 1 0
    B = np.array([[0b01001101]], dtype=np.uint8)   # 0 1 0 0 1 1 0 1  (complement)

    cos_buggy = cosine(unpack_buggy(A, C).ravel(), unpack_buggy(B, C).ravel())
    cos_fixed = cosine(unpack_fixed(A, C).ravel(), unpack_fixed(B, C).ravel())

    print("-" * 64)
    print("Downstream: cosine of two bitwise-complementary embeddings")
    print("(true answer is -1.0: they are exact opposites)")
    print("-" * 64)
    print()
    print(f"  buggy cosine          : {cos_buggy:+.6f}   <-- looks ~uncorrelated, WRONG")
    print(f"  fixed cosine          : {cos_fixed:+.6f}   <-- correct")
    print()
    print("  Why +0.008? With values in {1, 255}, complements give")
    print("  dot = 255*1 + 1*255 per pair, norms dominated by 255**2:")
    print("    (255*1 + 1*255) / (255**2 + 1**2) = 510 / 65026 = %.6f" % (510 / 65026))
    print()

    leaked = 255.0 in buggy
    near_008 = abs(cos_buggy - 0.007843) < 1e-4
    flipped = abs(cos_fixed - (-1.0)) < 1e-9
    ok = leaked and near_008 and flipped
    verdict = "REPRODUCED" if ok else "NOT REPRODUCED"
    print("=" * 64)
    print(f"  255.0 leaked into 'sign' output ........ {leaked}")
    print(f"  buggy cosine ~ +0.008 (false signal) ... {near_008}")
    print(f"  fixed cosine = -1.0 (correct) .......... {flipped}")
    print(f"  RESULT: {verdict}")
    print("=" * 64)


if __name__ == "__main__":
    main()
