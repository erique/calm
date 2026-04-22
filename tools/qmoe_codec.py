# QMoE ternary dictionary codec.
#
# Reimplements qmoe/sub1.py:setup() to regenerate the decoder LUT and trie,
# plus a pure-Python reference decoder used for the conversion golden test.
#
# Format recap per expert matrix:
#   w_comp      : uint16[L]         bitstream of dictionary indices
#   row_off     : int32[height+1]   cumulative offsets into w_comp
#   ter_minmax  : bf16[2*height]    per-row (min, max) scales
#   dec         : int32[2 * 2^16]   decoder LUT (shared, regenerated from constants)
#
# Each 16-bit dictionary code advances up to 28 ternary weights of a row.
# dec[2*i+0] packs pairs 0..6 (14 trits) + length_in_pairs in low 4 bits.
# dec[2*i+1] packs pairs 7..13 (14 trits) + length_in_pairs in low 4 bits.
# Each "pair" encodes two trits as one index 0..8.

import heapq
import numpy as np

COUNT = 1 << 16
ZEROS = 0.885
PAIR_PROBS = [ZEROS] + [(1.0 - ZEROS) / 2.0] * 2


def _pair_probs():
    # P(pair_ij) = P(trit_i) * P(trit_j); 9 pairs total.
    out = []
    for i in range(3):
        for j in range(3):
            out.append(PAIR_PROBS[i] * PAIR_PROBS[j])
    return out


def build_dec_trie():
    """Regenerate the decoder LUT and encoding trie. Matches qmoe/sub1.py:setup()."""
    probs = _pair_probs()

    # Huffman-like: pick the 2^16 most-probable sequences of pair-indices,
    # each up to 14 pairs (= 28 trits) long.
    res = []
    pq = [(-1.0, [])]
    while len(res) < COUNT:
        top = heapq.heappop(pq)
        if top[0] != -1.0:
            res.append(top)
        if len(top[1]) == 14:
            continue
        for i in range(len(probs)):
            heapq.heappush(pq, (top[0] * probs[i], top[1] + [i]))

    # dec layout per 32-bit word (one of two halves of a code):
    #   bits [4..31]: 7 pair-of-trits, 4 bits each (low-trit bits [4k+4..4k+5], high-trit bits [4k+6..4k+7])
    #   bits [0..3]:  length_in_pairs (0..14)
    dec = np.zeros(2 * COUNT, dtype=np.uint32)
    for i in range(COUNT):
        pairs = res[i][1]
        word0 = 0
        for j, r in enumerate(pairs[:7]):
            word0 |= (r % 3) << (4 * j + 0)
            word0 |= (r // 3) << (4 * j + 2)
        word0 = (word0 << 4) | len(pairs)
        word1 = 0
        for j, r in enumerate(pairs[7:]):
            word1 |= (r % 3) << (4 * j + 0)
            word1 |= (r // 3) << (4 * j + 2)
        word1 = (word1 << 4) | len(pairs)
        dec[2 * i + 0] = word0
        dec[2 * i + 1] = word1
    dec = dec.astype(np.int32)

    # Trie for encoding: a node is a dict[int, dict-or-idx-marker].
    trie = {}
    for i, r in enumerate(res):
        _trie_add(trie, r[1], i)

    # Flatten to an array form that matches the CUDA kernel's expectation.
    # trie_arr[n][pair] = next node index (or COUNT for root), -1 means terminal here.
    trie_arr = np.full((COUNT + 1, len(probs)), -1, dtype=np.int32)

    def _fill(node):
        idx = node.get(-1, COUNT)
        for k, v in node.items():
            if k != -1:
                trie_arr[idx][k] = v[-1] if -1 in v else COUNT
                _fill(v)

    _fill(trie)

    return dec, trie_arr, res


def _trie_add(trie, seq, idx, i=0):
    if i == len(seq):
        trie[-1] = idx
    else:
        trie[seq[i]] = _trie_add(trie.get(seq[i], {}), seq, idx, i + 1)
    return trie


def decode_row(w_comp_row, dec, termin, termax):
    """Reference decoder for a single row of a compressed matrix.

    Parameters
    ----------
    w_comp_row : np.ndarray[uint16]      the row's slice of w_comp
    dec        : np.ndarray[int32, 2*COUNT]  decoder LUT
    termin     : float                    per-row min-scale
    termax     : float                    per-row max-scale

    Returns
    -------
    np.ndarray[float32]  dense ternary row: {termin, 0, termax}
    """
    out = []
    values = [0.0, float(termin), float(termax)]
    for code in w_comp_row:
        code = int(code) & 0xFFFF
        w0 = int(dec[2 * code + 0]) & 0xFFFFFFFF
        w1 = int(dec[2 * code + 1]) & 0xFFFFFFFF
        length_pairs = w0 & 0xF  # 0..14, same value stored in w1
        # Decode length_pairs pairs = 2*length_pairs trits.
        # Trit index t ∈ [0, 2*length_pairs) maps to word halves as:
        #   half = t // 14, dig = t % 14, extract bits [4+2*dig .. 4+2*dig+1] of the word.
        for t in range(2 * length_pairs):
            word = w0 if t < 14 else w1
            dig = t if t < 14 else t - 14
            ter = (word >> (4 + 2 * dig)) & 0x3
            out.append(values[ter])
    return np.asarray(out, dtype=np.float32)


def matvec(x, w_comp, row_off, ter_minmax, dec, width):
    """Reference QMoE mat*vec: y = W @ x where W is the decompressed (height, width) matrix.

    This is the correctness oracle for the CUDA kernel in qmoe.cuh. Runs in
    pure numpy, no torch needed. Use on a single row of the matrix or the
    whole matrix — the `width` arg tells us where each row's trits end.

    Parameters
    ----------
    x          : np.ndarray[float32, (width,)]
    w_comp     : np.ndarray[uint16, (L,)]
    row_off    : np.ndarray[int32, (height+1,)]
    ter_minmax : np.ndarray[float32, (2*height,)]  [min_0, max_0, min_1, max_1, ...]
    dec        : np.ndarray[int32, (2*COUNT,)]
    width      : int  row width (number of trits per row)

    Returns
    -------
    y : np.ndarray[float32, (height,)]
    """
    assert x.dtype == np.float32, x.dtype
    assert x.shape == (width,), x.shape
    height = row_off.shape[0] - 1
    y = np.zeros(height, dtype=np.float32)
    for r in range(height):
        lo = int(row_off[r])
        hi = int(row_off[r + 1])
        termin = float(ter_minmax[2 * r + 0])
        termax = float(ter_minmax[2 * r + 1])
        row = decode_row(w_comp[lo:hi], dec, termin, termax)
        # Decoded row length must equal width by construction; the encoder
        # flushes codes at row boundaries (see qmoe/sub1.py:Sub1PreparePack).
        y[r] = float(np.dot(row, x))
    return y


def decode_matrix(w_comp, row_off, ter_minmax, dec, width):
    """Decode the full compressed matrix into a dense float32 (height, width) array.

    ter_minmax is interleaved: [min_0, max_0, min_1, max_1, ...].
    """
    height = len(row_off) - 1
    out = np.zeros((height, width), dtype=np.float32)
    for row in range(height):
        lo = int(row_off[row])
        hi = int(row_off[row + 1])
        termin = float(ter_minmax[2 * row + 0])
        termax = float(ter_minmax[2 * row + 1])
        decoded = decode_row(w_comp[lo:hi], dec, termin, termax)
        if len(decoded) != width:
            raise ValueError(
                f"row {row}: decoded {len(decoded)} trits, expected width {width}"
            )
        out[row, :] = decoded
    return out


# -----------------------------------------------------------------------------
# Ternary extraction + chunked-row variant (qmoe1c).
# The baseline format makes each row a single variable-length bitstream; codes
# cannot be jumped into without sequentially scanning from the row start. The
# chunked variant divides each row into fixed-trit chunks (default 256), each
# independently decodable from its own starting w_comp offset. Cost: ~a few
# percent extra bits due to flushing the trie walk at every chunk boundary.
# Win: within a row, chunks can decode in parallel — the critical path for
# beating the paper's 3× on GPU.
# -----------------------------------------------------------------------------


def decode_row_to_trits(w_comp_row, dec):
    """Return the ternary index sequence (0/1/2) for a compressed row slice.

    Unlike decode_row(), this does NOT apply termin/termax — the raw trit index
    is what you want when re-encoding into a different format.
    """
    out = []
    for code in w_comp_row:
        code = int(code) & 0xFFFF
        w0 = int(dec[2 * code + 0]) & 0xFFFFFFFF
        w1 = int(dec[2 * code + 1]) & 0xFFFFFFFF
        length_pairs = w0 & 0xF
        for t in range(2 * length_pairs):
            word = w0 if t < 14 else w1
            dig = t if t < 14 else t - 14
            out.append((word >> (4 + 2 * dig)) & 0x3)
    return np.asarray(out, dtype=np.uint8)


def decode_matrix_to_trits(w_comp, row_off, dec, width):
    """Full (height, width) matrix of trit indices (0/1/2)."""
    height = len(row_off) - 1
    out = np.zeros((height, width), dtype=np.uint8)
    for r in range(height):
        lo = int(row_off[r])
        hi = int(row_off[r + 1])
        trits = decode_row_to_trits(w_comp[lo:hi], dec)
        if len(trits) != width:
            raise ValueError(f"row {r}: got {len(trits)} trits, expected {width}")
        out[r, :] = trits
    return out


def _encode_segment(trits, trie_arr):
    """Greedy trie-walk encoder for a sequence of trits (len % 2 == 0).

    Mirrors qmoe/sub1_cuda_kernel.cu:Sub1PreparePack. Emits the final node
    (flush) — callers stitch chunks together and don't strip this flush; it's
    the explicit "end of this segment" marker that the decoder needs.

    Returns: list[int] of 16-bit code values.
    """
    # TRIE_ROOT index equals COUNT (see build_dec_trie where trie_arr has
    # COUNT+1 rows, the root row at index COUNT).
    ROOT = COUNT
    node = ROOT
    codes = []
    n = len(trits)
    if n % 2 != 0:
        raise ValueError(f"segment length {n} must be a multiple of 2")
    for i in range(0, n, 2):
        # num = 3 * trits[i+1] + trits[i]  (pair encoding, matches Sub1PreparePack)
        num = 3 * int(trits[i + 1]) + int(trits[i])
        nxt = int(trie_arr[node, num])
        if nxt == -1:
            # Dead end: emit current node (which always has a dictionary entry)
            # and restart from root with this pair.
            codes.append(node)
            node = trie_arr[ROOT, num]
        else:
            node = nxt
    # Flush whatever's left — node always corresponds to a real dictionary entry.
    codes.append(node)
    return codes


def encode_row_chunked(trits_row, trie_arr, chunk_trits):
    """Encode one ternary row into chunks of `chunk_trits` trits.

    chunk_trits must be even. Returns (codes, chunk_off) where:
       codes      : np.ndarray[uint16, (L,)]
       chunk_off  : np.ndarray[int32, (n_chunks+1,)] indices into `codes`.
                    chunk i occupies codes[chunk_off[i] .. chunk_off[i+1]).
    """
    if chunk_trits % 2 != 0:
        raise ValueError("chunk_trits must be even")
    width = len(trits_row)
    n_chunks = (width + chunk_trits - 1) // chunk_trits
    all_codes = []
    chunk_off = [0]
    for c in range(n_chunks):
        lo = c * chunk_trits
        hi = min(lo + chunk_trits, width)
        seg = trits_row[lo:hi]
        if len(seg) % 2 != 0:
            # Pad the final partial pair with a zero trit — the decoder knows
            # to stop at `chunk_trits_expected` so the pad is discarded.
            seg = np.concatenate([seg, np.zeros(1, dtype=np.uint8)])
        codes = _encode_segment(seg, trie_arr)
        all_codes.extend(codes)
        chunk_off.append(len(all_codes))
    return np.asarray(all_codes, dtype=np.uint16), np.asarray(chunk_off, dtype=np.int32)


def decode_row_chunked(codes, chunk_off, dec, termin, termax, width, chunk_trits):
    """Inverse of encode_row_chunked(). Returns dense float32 row of length `width`."""
    values = np.array([0.0, termin, termax], dtype=np.float32)
    out = np.zeros(width, dtype=np.float32)
    for c in range(len(chunk_off) - 1):
        lo = int(chunk_off[c])
        hi = int(chunk_off[c + 1])
        tr_lo = c * chunk_trits
        tr_hi = min(tr_lo + chunk_trits, width)
        seg_trits_full = decode_row_to_trits(codes[lo:hi], dec)
        expected = tr_hi - tr_lo
        # encode may have padded the final chunk to an even length; trim.
        if len(seg_trits_full) < expected:
            raise ValueError(f"chunk {c}: decoded {len(seg_trits_full)} trits, expected {expected}")
        seg_trits = seg_trits_full[:expected]
        out[tr_lo:tr_hi] = values[seg_trits]
    return out
