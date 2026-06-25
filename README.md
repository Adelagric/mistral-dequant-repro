# Mistral cookbook: binary embedding dequantization returns `255.0`, not `-1`

A `uint8` underflow in the binary/ubinary embedding dequantization helper makes
"sign" bits come out as `255.0` instead of `-1.0`. The function's docstring
promises values `+/-1`; it actually returns values in `{1.0, 255.0}`. The
committed notebook's own stored output already shows it.

**Upstream file:** [`mistral/embeddings/dequantization.ipynb`](https://github.com/mistralai/cookbook/blob/main/mistral/embeddings/dequantization.ipynb)
in [`mistralai/cookbook`](https://github.com/mistralai/cookbook).

## The cause (one line)

```python
bits = np.unpackbits(arr, axis=-1)[..., :C]      # dtype is uint8
return torch.from_numpy(bits * 2 - 1).float()    # 0*2-1 wraps to 255 in uint8
```

`np.unpackbits` returns **uint8**. Mapping `{0,1} -> {-1,+1}` via `bits * 2 - 1`
is done *in uint8*, so a `0`-bit computes `0*2 - 1`, underflows, and wraps to
**255**. The `.float()` cast runs *after* the wrap, so it just preserves `255.0`.
(`torch` only does the cast here — the bug is pure numpy, which is why this repro
needs no torch.)

## The fix (one line)

Widen to a signed dtype **before** the arithmetic:

```python
bits = np.unpackbits(arr, axis=-1)[..., :C].astype(np.int16)  # then * 2 - 1
```

Now `0 -> -1`, `1 -> +1`, and the docstring's `+/-1` contract holds.

## The committed notebook already shows the bug

The stored cell outputs in the upstream `.ipynb` (for both `embed_bin` and
`embed_ubin`) literally read:

```
tensor([255., 255.,   1.,   1., 255., 255.,   1.,   1., 255.,   1., ...])
```

A `±1` dequantization that emits `255.` is wrong on its face — the evidence was
committed alongside the bug.

## Offline repro (5 lines, pure numpy)

```python
import numpy as np
arr  = np.array([[0b10110010]], dtype=np.uint8)        # bits: 1 0 1 1 0 0 1 0
bits = np.unpackbits(arr, axis=-1)[..., :8]            # uint8
print((bits * 2 - 1).astype(np.float32))               # buggy -> [1. 255. 1. 1. 255. 255. 1. 255.]
print((bits.astype(np.int16) * 2 - 1).astype(np.float32))  # fixed -> [1. -1. 1. 1. -1. -1. 1. -1.]
```

## Downstream impact (this is the part that bites)

Dequantized binary embeddings feed cosine similarity in retrieval / RAG. Take two
embeddings that are exact **bitwise complements** — maximally dissimilar, true
cosine `-1.0`:

| | cosine of complements | meaning |
|---|---|---|
| buggy (`{1, 255}`) | **`+0.008`** | looks ~uncorrelated — silently wrong |
| fixed (`{-1, +1}`) | **`-1.0`** | correct |

With values in `{1, 255}` the geometry collapses: every dot product is dominated
by the `255**2` terms, so opposite vectors look nearly orthogonal. The closed
form for the complementary case is dimension-independent:

```
(255*1 + 1*255) / (255**2 + 1**2) = 510 / 65026 = 0.007843
```

So ranking on dequantized binary embeddings doesn't error — it just quietly
returns near-meaningless scores. A silent correctness failure, not a crash.

## Run it

```bash
pip install -r requirements.txt        # just numpy
python3 repro.py
python3 -m unittest test_repro.py
```

## Honest scope

- The wrap is reproduced exactly in pure numpy; `repro.py` mirrors the upstream
  `np.unpackbits(...) * 2 - 1` on a `uint8` array, which is the same operation
  the notebook performs before its `torch` cast.
- The `+0.008` figure is the cosine for the *bitwise-complement* case
  specifically (the cleanest demonstration), and it is essentially
  dimension-independent. Arbitrary vector pairs are distorted by the same `255`
  contamination but by different amounts.
- This documents one helper in one notebook. It does not claim anything about
  Mistral's production embedding service or other code paths.
