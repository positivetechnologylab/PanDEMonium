"""An ``ldpc``-backed BP decoder with the same interface as :class:`BPDecoder`.

Wraps the C++ decoders from the ``ldpc`` library (v2).  Parameter translation:

* ``method="sum_product"`` -> ``bp_method="product_sum"``
* ``method="min_sum"``, ``alpha`` -> ``bp_method="minimum_sum"``,
  ``ms_scaling_factor=alpha``
* flooding schedule -> ``schedule="parallel"``
* ``error_priors`` -> ``error_channel`` (as a plain Python list; ``ldpc``
  rejects ndarrays here)

OSD note: the numpy OSD exposes two knobs (``osd_order``, ``osd_cs_count``);
``ldpc``'s combination sweep (``osd_cs``) has one.  ``osd_order >= 1`` maps to
``osd_cs`` with ``osd_order=osd_cs_count``, so this backend does not reproduce
the numpy OSD bit-for-bit -- compare logical error rates, not corrections.
"""

from __future__ import annotations

import numpy as np
from ldpc import BpDecoder, BpOsdDecoder

from .bp import as_binary_csr

_BP_METHOD = {"sum_product": "product_sum", "min_sum": "minimum_sum"}


class LdpcBPDecoder:
    """``ldpc``-backed replacement for :class:`~perturbation_bp.decoders.bp.BPDecoder`.

    Parameters match ``BPDecoder``; see there for their meaning.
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

        if method not in _BP_METHOD:
            raise ValueError("method must be 'sum_product' or 'min_sum'")
        self.method = method
        self.max_iter = int(max_iter)
        self.alpha = float(alpha)
        self.osd_order = int(osd_order)
        self.osd_cs_count = int(osd_cs_count)

        bp_kwargs = dict(
            error_channel=self._channel(error_priors),
            max_iter=self.max_iter,
            bp_method=_BP_METHOD[method],
            ms_scaling_factor=self.alpha,
            schedule="parallel",
        )
        if self.osd_order < 0:
            self._dec = BpDecoder(self.H, **bp_kwargs)
        elif self.osd_order == 0:
            self._dec = BpOsdDecoder(self.H, osd_method="osd_0", osd_order=0, **bp_kwargs)
        else:
            self._dec = BpOsdDecoder(
                self.H, osd_method="osd_cs", osd_order=self.osd_cs_count, **bp_kwargs
            )

        self._bp_dec = None

    def _channel(self, error_priors) -> list[float]:
        priors = np.broadcast_to(np.asarray(error_priors, dtype=float), (self.n,))
        if np.any((priors <= 0) | (priors >= 1)):
            raise ValueError("error_priors must lie strictly in (0, 1)")
        return list(map(float, priors))

    def set_priors(self, error_priors) -> None:
        """Replace the prior error probabilities in place (reuses the C++ object)."""
        channel = self._channel(error_priors)
        self._dec.error_channel = channel
        if self._bp_dec is not None:
            self._bp_dec.error_channel = channel

    def syndrome_of(self, correction) -> np.ndarray:
        """``H @ correction mod 2`` as a uint8 array."""
        return ((self.H @ np.asarray(correction, dtype=np.int64)) & 1).astype(np.uint8)

    def decode(self, syndrome, *, max_iter: int | None = None, run_osd: bool = True):
        """Decode a single syndrome: ``(correction, converged, n_iter)``.

        ``converged`` reports *BP* convergence (``False`` on an OSD-repaired
        shot, matching the numpy decoder).

        An all-zero syndrome is answered here, as 1 iteration like every other
        backend: ``ldpc`` returns the zero correction without running BP and
        leaves ``iter`` at the previous decode's count.
        """
        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        if s.size != self.m:
            raise ValueError(f"syndrome must have length {self.m}, got {s.size}")
        if not s.any():
            return np.zeros(self.n, dtype=np.uint8), True, 1

        limit = self.max_iter if max_iter is None else int(max_iter)
        if run_osd or self.osd_order < 0:
            dec = self._dec
        else:
            if self._bp_dec is None:
                self._bp_dec = BpDecoder(
                    self.H,
                    error_channel=list(map(float, self._dec.error_channel)),
                    max_iter=self.max_iter,
                    bp_method=_BP_METHOD[self.method],
                    ms_scaling_factor=self.alpha,
                    schedule="parallel",
                )
            dec = self._bp_dec

        if limit == self.max_iter:
            correction = np.asarray(dec.decode(s), dtype=np.uint8)
            return correction, bool(dec.converge), int(dec.iter)

        dec.max_iter = limit
        try:
            correction = np.asarray(dec.decode(s), dtype=np.uint8)
            return correction, bool(dec.converge), int(dec.iter)
        finally:
            dec.max_iter = self.max_iter
