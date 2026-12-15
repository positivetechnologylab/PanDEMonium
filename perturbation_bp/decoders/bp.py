"""A numpy belief-propagation (BP) decoder, plus DEM -> matrix conversion.

The decoder operates on a binary parity-check matrix ``H`` (shape ``m x n``)
over GF(2).  Given a measured syndrome ``s`` (length ``m``) and per-bit prior
error probabilities, it runs log-domain message passing on the Tanner graph to
estimate the most likely error pattern ``e`` (length ``n``) satisfying
``H @ e % 2 == s``.

Two check-node update rules are provided:

* ``"sum_product"`` -- the exact (within the tree approximation) BP rule using
  ``tanh``/``atanh``.
* ``"min_sum"`` -- the cheaper, hardware-friendly approximation with an optional
  normalization factor ``alpha``.

A "flooding" (fully parallel) schedule is used: in every iteration all
variable->check messages are updated simultaneously, then all check->variable
messages.

``H`` is held as a sparse CSR matrix throughout.  Circuit-level DEMs are large
(the [[288,12,18]] BB circuit has 5184 detectors x 206496 mechanisms, ~1 GB
dense), and every sinter worker builds its own decoders, so a dense copy per
worker does not fit in memory.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import stim
from scipy.sparse import csr_matrix


def as_binary_csr(H) -> csr_matrix:
    """Convert a dense or sparse 0/1 matrix to a canonical uint8 CSR matrix."""
    Hs = csr_matrix(H, dtype=np.uint8)
    Hs.eliminate_zeros()
    Hs.sort_indices()
    if Hs.nnz and np.any(Hs.data != 1):
        raise ValueError("H must have 0/1 entries")
    return Hs


class BPDecoder:
    """Belief-propagation decoder over a binary parity-check matrix.

    Parameters
    ----------
    H:
        Parity-check matrix of shape ``(m, n)`` with 0/1 entries, dense or
        sparse.  Stored as CSR in ``self.H``.
    error_priors:
        Prior probability that each of the ``n`` bits is in error.  Either a
        scalar (applied to every bit) or an array of length ``n``.
    max_iter:
        Maximum number of message-passing iterations.
    method:
        ``"sum_product"`` or ``"min_sum"``.
    alpha:
        Normalization factor for the min-sum rule (ignored for sum-product).
    osd_order:
        ``< 0`` disables OSD (pure BP); ``0`` runs OSD-0; ``w >= 1`` runs an
        order-w combination sweep over the ``osd_cs_count`` least reliable free
        columns.  OSD only fires when BP itself fails to converge.  This OSD
        builds a dense copy of ``H`` per call, so it is only practical on small
        codes -- use the ``ldpc`` backend for OSD on circuit-level BB codes.
    osd_cs_count:
        Combination-sweep window size.
    """

    def __init__(
        self,
        H,
        error_priors=0.01,
        max_iter: int = 100,
        method: str = "sum_product",
        alpha: float = 1.0,
        osd_order: int = -1,
        osd_cs_count: int = 15,
    ):
        self.H = as_binary_csr(H)
        self.m, self.n = self.H.shape

        if method not in ("sum_product", "min_sum"):
            raise ValueError("method must be 'sum_product' or 'min_sum'")
        self.method = method
        self.max_iter = int(max_iter)
        self.alpha = float(alpha)
        self.osd_order = int(osd_order)
        self.osd_cs_count = int(osd_cs_count)

        self.set_priors(error_priors)

        # Tanner-graph edge list.  Each edge connects check `chk` to bit `bit`.
        # CSR.nonzero() yields edges in row-major order, so the edges of each
        # check occupy one contiguous slice -- which the vectorized check-node
        # updates rely on (np.*.reduceat over per-check segments).
        self.chk_idx, self.bit_idx = self.H.nonzero()
        self.n_edges = self.chk_idx.size
        self._build_edge_segments()

    def set_priors(self, error_priors) -> None:
        """Replace the prior error probabilities in place.

        Nothing structural depends on the priors, so only ``priors`` and
        ``prior_llr`` need recomputing -- far cheaper than building a new
        decoder.
        """
        priors = np.broadcast_to(np.asarray(error_priors, dtype=float), (self.n,))
        if np.any((priors <= 0) | (priors >= 1)):
            raise ValueError("error_priors must lie strictly in (0, 1)")
        self.priors = priors.copy()
        # Prior log-likelihood ratios:  lambda_i = log(P(e_i=0) / P(e_i=1)).
        self.prior_llr = np.log((1.0 - self.priors) / self.priors)

    def _build_edge_segments(self) -> None:
        """Precompute the per-check edge grouping used by the check updates.

        Empty checks are excluded because ``reduceat`` cannot express a
        zero-length segment.
        """
        chk = self.chk_idx
        if chk.size and np.any(np.diff(chk) < 0):
            raise RuntimeError("edge list is not grouped by check index")
        counts = np.bincount(chk, minlength=self.m)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        self._nonempty_rows = counts > 0
        self._seg_starts = starts[self._nonempty_rows]
        self._edge_idx = np.arange(self.n_edges)

    def syndrome_of(self, correction) -> np.ndarray:
        """``H @ correction mod 2`` as a uint8 array."""
        return ((self.H @ np.asarray(correction, dtype=np.int64)) & 1).astype(np.uint8)

    # ------------------------------------------------------------------ #
    # Core message passing
    # ------------------------------------------------------------------ #
    def decode(self, syndrome, *, max_iter: int | None = None, run_osd: bool = True):
        """Decode a single syndrome.

        Returns
        -------
        correction : np.ndarray
            Estimated error pattern (length ``n``, dtype uint8).  Always satisfies
            the syndrome when OSD is enabled; otherwise it is the raw BP hard
            decision (which may not).
        converged : bool
            ``True`` if *BP* found a consistent pattern on its own.  When BP fails
            and OSD repairs the shot, this stays ``False``.
        n_iter : int
            Number of BP iterations actually run.
        """
        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        if s.size != self.m:
            raise ValueError(f"syndrome must have length {self.m}, got {s.size}")

        chk, bit = self.chk_idx, self.bit_idx
        # Sign multiplier per check: violated checks (s=1) flip the message sign.
        chk_sign = np.where(s == 1, -1.0, 1.0)

        # var->chk messages start at the prior LLR of the incident bit.
        msg_v2c = self.prior_llr[bit].copy()
        posterior = self.prior_llr.copy()

        correction = np.zeros(self.n, dtype=np.uint8)
        converged = False
        n_iter = 0
        limit = self.max_iter if max_iter is None else int(max_iter)

        for n_iter in range(1, limit + 1):
            if self.method == "sum_product":
                msg_c2v = self._check_update_sum_product(msg_v2c, chk, chk_sign)
            else:
                msg_c2v = self._check_update_min_sum(msg_v2c, chk, chk_sign)

            posterior = self.prior_llr + np.bincount(bit, weights=msg_c2v, minlength=self.n)
            correction = (posterior < 0).astype(np.uint8)

            if np.array_equal(self.syndrome_of(correction), s):
                converged = True
                break

            # m_{i->j} = lambda_i + sum_{j' != j} m_{j'->i} = posterior_i - m_{j->i}
            msg_v2c = posterior[bit] - msg_c2v

        if not converged and run_osd and self.osd_order >= 0:
            correction = self._osd(s, posterior)

        return correction, converged, n_iter

    def _check_update_sum_product(self, msg_v2c, chk, chk_sign):
        """Tanh-rule check-node update (sum-product), vectorized over edges."""
        m = self.m
        t = np.tanh(np.clip(msg_v2c / 2.0, -30, 30))
        # Per-check product of all incident t-values, via sign + log-magnitude so
        # the self edge can be divided out without catastrophic cancellation.
        neg = t < 0.0
        logmag = np.log(np.abs(t) + 1e-12)

        parity = np.bincount(chk[neg], minlength=m) & 1
        ext_sign = (1.0 - 2.0 * parity)[chk] * np.where(neg, -1.0, 1.0)

        sum_logmag = np.zeros(m)
        if self._seg_starts.size:
            sum_logmag[self._nonempty_rows] = np.add.reduceat(logmag, self._seg_starts)
        ext_prod = ext_sign * np.exp(sum_logmag[chk] - logmag)
        ext_prod = np.clip(ext_prod, -1 + 1e-12, 1 - 1e-12)

        return chk_sign[chk] * 2.0 * np.arctanh(ext_prod)

    def _check_update_min_sum(self, msg_v2c, chk, chk_sign):
        """Normalized min-sum check-node update, vectorized over all edges.

        The two per-check minima must be taken *with multiplicity*: when the
        smallest magnitude appears twice, ``min2 == min1``, so an edge that
        attains the minimum still sees the other copy when its own contribution
        is excluded.  Masking every entry equal to ``min1`` would silently
        overestimate ``min2``; only the first occurrence is masked here.
        """
        m = self.m
        neg = msg_v2c < 0.0  # sign(0) == +1
        mag = np.abs(msg_v2c)

        # Per-check parity of the message signs, then exclude this edge's own
        # sign (multiplying by it a second time cancels it).
        parity = np.bincount(chk[neg], minlength=m) & 1
        ext_sign = (1.0 - 2.0 * parity)[chk] * np.where(neg, -1.0, 1.0)

        starts, ne = self._seg_starts, self._nonempty_rows
        min1 = np.full(m, np.inf)
        min2 = np.full(m, np.inf)
        if starts.size:
            min1[ne] = np.minimum.reduceat(mag, starts)
            # First edge attaining the per-check minimum; masking exactly one
            # occurrence is what preserves multiplicity in min2.
            hit = np.where(mag == min1[chk], self._edge_idx, self.n_edges)
            first = np.minimum.reduceat(hit, starts)
            masked = mag.copy()
            masked[first] = np.inf
            min2[ne] = np.minimum.reduceat(masked, starts)

        ext_mag = np.where(mag == min1[chk], min2[chk], min1[chk])
        # Degree-1 checks leave min2 == inf: emit 0.0 (no information).
        ext_mag[~np.isfinite(ext_mag)] = 0.0

        return chk_sign[chk] * self.alpha * ext_sign * ext_mag

    # ------------------------------------------------------------------ #
    # Ordered-statistics decoding (post-processing)
    # ------------------------------------------------------------------ #
    def _osd(self, s, posterior_llr):
        """Repair a failed BP run with ordered-statistics decoding.

        Uses BP's posterior LLRs as soft reliabilities: columns of ``H`` are
        ordered most-likely-error first (ascending LLR), a full-rank basis is
        selected greedily by GF(2) Gauss-Jordan elimination, and ``H @ e == s``
        is solved exactly on that basis with the remaining bits set to 0
        (OSD-0).  For ``osd_order >= 1`` an order-w combination sweep flips small
        subsets of the least-reliable free columns and keeps the lowest-weight
        valid solution.
        """
        n, m = self.n, self.m
        order = np.argsort(posterior_llr, kind="stable")

        # Augmented [H_permuted | s], reduced to RREF over GF(2).
        M = np.empty((m, n + 1), dtype=np.uint8)
        M[:, :n] = self.H[:, order].toarray()
        M[:, n] = s

        pivot_cols = []
        r = 0
        for col in range(n):
            nz = np.nonzero(M[r:, col])[0]
            if nz.size == 0:
                continue
            pr = r + nz[0]
            if pr != r:
                M[[r, pr]] = M[[pr, r]]
            others = np.nonzero(M[:, col])[0]
            others = others[others != r]
            if others.size:
                M[others] ^= M[r]
            pivot_cols.append(col)
            r += 1
            if r == m:
                break

        rank = r
        pivot_cols = np.asarray(pivot_cols, dtype=int)
        rhs = M[:rank, n].copy()

        e_perm = np.zeros(n, dtype=np.uint8)
        e_perm[pivot_cols] = rhs

        if self.osd_order >= 1 and self.osd_cs_count > 0:
            is_pivot = np.zeros(n, dtype=bool)
            is_pivot[pivot_cols] = True
            free_cols = np.nonzero(~is_pivot)[0]
            # Ascending permuted index == ascending LLR, so these are the
            # least-reliable (most error-prone) free bits.
            window = free_cols[: self.osd_cs_count]
            T = M[:rank, window]

            best_e = e_perm
            best_w = int(best_e.sum())
            k = len(window)
            for ww in range(1, min(self.osd_order, k) + 1):
                for combo in combinations(range(k), ww):
                    sel = list(combo)
                    pivot_bits = (rhs ^ (T[:, sel].sum(axis=1) & 1)) & 1
                    weight = ww + int(pivot_bits.sum())
                    if weight < best_w:
                        e_try = np.zeros(n, dtype=np.uint8)
                        e_try[window[sel]] = 1
                        e_try[pivot_cols] = pivot_bits
                        best_e, best_w = e_try, weight
            e_perm = best_e

        correction = np.zeros(n, dtype=np.uint8)
        correction[order] = e_perm
        return correction


def dem_to_matrices(dem: stim.DetectorErrorModel):
    """Extract ``(H, priors, obs_matrix)`` from a ``stim.DetectorErrorModel``.

    * ``H`` (``num_detectors x num_errors``, CSR) maps error mechanisms to the
      detectors they flip.
    * ``priors`` is the probability of each error mechanism.
    * ``obs_matrix`` (``num_observables x num_errors``, CSR) maps error
      mechanisms to the logical observables they flip.

    Decomposed DEMs (``D0 D1 ^ D2``) are handled by XOR-ing the components, so a
    detector named in two components cancels as it physically would.
    """
    det_rows, det_cols, obs_rows, obs_cols, priors = [], [], [], [], []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        j = len(priors)
        priors.append(inst.args_copy()[0])
        dets: set[int] = set()
        obs: set[int] = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets ^= {t.val}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        det_rows.extend(dets)
        det_cols.extend([j] * len(dets))
        obs_rows.extend(obs)
        obs_cols.extend([j] * len(obs))

    num_err = len(priors)
    H = csr_matrix(
        (np.ones(len(det_rows), dtype=np.uint8), (det_rows, det_cols)),
        shape=(dem.num_detectors, num_err),
    )
    obs_matrix = csr_matrix(
        (np.ones(len(obs_rows), dtype=np.uint8), (obs_rows, obs_cols)),
        shape=(dem.num_observables, num_err),
    )
    return as_binary_csr(H), np.asarray(priors, dtype=float), as_binary_csr(obs_matrix)
