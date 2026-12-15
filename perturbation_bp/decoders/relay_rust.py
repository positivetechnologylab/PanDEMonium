"""The Rust ``relay_bp`` decoders, behind this repo's decoder interface.

Two backends:

* ``relay_rust``  -> ``relay_bp.RelayDecoder*``    (Relay-BP; the paper's relay-bp)
* ``minsum_rust`` -> ``relay_bp.MinSumBPDecoder*``  (plain min-sum BP: the paper's
  mem-bp with ``gamma0`` set, its msl-bp with ``gamma0 = None``)

Measured on [[144,12,12]] at p=0.003, these run ~3.5x (f64) to ~4.7x (f32)
faster per shot than the Python clone in ``relay.py``, which stays as the
readable reference and as the only backend here with OSD post-processing.

Numeric types
-------------
``dtype`` picks the Rust decoder's numeric type: ``"f64"`` (default), ``"f32"``,
or the fixed-point integer types the paper uses to model hardware -- ``"i32"``
and ``"i64"`` for relay, plus ``"i8"``, ``"i16"`` and ``"fixed"`` for min-sum.

Integer types quantize through ``data_scale_value``: priors, memory strengths
and ``alpha`` are multiplied by it before being cast to the integer type, and
the min-sum normalization divides the two per-check message magnitudes by it
again.  It is therefore a fixed-point scale and **must be >= 1** -- a smaller
value truncates to 0 in the integer type and the Rust code then divides by
zero, killing the process with a panic rather than an exception.  This class
rejects that up front.  ``max_data_value`` clamps message magnitudes in scaled
units, e.g. ``2**16 - 1`` for 16-bit; the upstream test suite pairs
``data_scale_value=8.0`` with that clamp.  ``"fixed"`` takes ``int_bits`` and
``frac_bits`` instead.

The Rust decoders take their priors at construction and expose no setter, so
:meth:`set_priors` rebuilds the underlying object.  An ensemble builds one
decoder per member up front, so that costs nothing there.
"""

from __future__ import annotations

import numpy as np

# Imported at module level on purpose.  The registry loads this module only when
# a config actually asks for a Rust backend, so importing here costs the other
# backends nothing -- and a missing package then fails at config-load time
# instead of inside a sinter worker once the run is already going.  Nothing is
# ever substituted for a backend the config named.
import relay_bp

from .bp import as_binary_csr

_RELAY_TYPES = {"f32": "RelayDecoderF32", "f64": "RelayDecoderF64",
                "i32": "RelayDecoderI32", "i64": "RelayDecoderI64"}
_MIN_SUM_TYPES = {"f32": "MinSumBPDecoderF32", "f64": "MinSumBPDecoderF64",
                  "i8": "MinSumBPDecoderI8", "i16": "MinSumBPDecoderI16",
                  "i32": "MinSumBPDecoderI32", "i64": "MinSumBPDecoderI64",
                  "fixed": "MinSumBPDecoderFixed"}


class _RustDecoder:
    """Shared plumbing: matrix handling, priors, and the decode contract."""

    _TYPES: dict[str, str] = {}

    def __init__(self, H, error_priors, dtype: str, kwargs: dict):
        if dtype not in self._TYPES:
            raise ValueError(f"unknown dtype {dtype!r}; use one of {sorted(self._TYPES)}")
        scale = kwargs.get("data_scale_value")
        if dtype != "f32" and dtype != "f64" and scale is not None and scale < 1:
            raise ValueError(
                f"data_scale_value={scale} is < 1, which truncates to 0 in the {dtype} "
                "decoder and makes the Rust min-sum divide by zero (a panic, not an "
                "exception).  It is a fixed-point scale: use >= 1, e.g. 8.0."
            )
        self._cls = getattr(relay_bp, self._TYPES[dtype])
        self.dtype = dtype
        self._kwargs = kwargs
        self.H = as_binary_csr(H)
        self.m, self.n = self.H.shape
        self.set_priors(error_priors)

    def set_priors(self, error_priors) -> None:
        """Rebuild the Rust decoder around new priors."""
        priors = np.broadcast_to(np.asarray(error_priors, dtype=np.float64), (self.n,))
        if np.any((priors <= 0) | (priors >= 1)):
            raise ValueError("error_priors must lie strictly in (0, 1)")
        self.priors = np.ascontiguousarray(priors)
        self._dec = self._cls(self.H, self.priors, **self._kwargs)

    def syndrome_of(self, correction) -> np.ndarray:
        """``H @ correction mod 2`` as a uint8 array."""
        return ((self.H @ np.asarray(correction, dtype=np.int64)) & 1).astype(np.uint8)

    def _build_raw(self, **overrides):
        """Construct an underlying ``relay_bp`` decoder with overridden parameters."""
        return self._cls(self.H, self.priors, **{**self._kwargs, **overrides})

    def _decode_raw(self, raw_dec, syndrome):
        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        if s.size != self.m:
            raise ValueError(f"syndrome must have length {self.m}, got {s.size}")
        result = raw_dec.decode_detailed(s)
        return (np.asarray(result.decoding, dtype=np.uint8),
                bool(result.success),
                int(result.iterations))

    def decode(self, syndrome):
        """Decode a single syndrome: ``(correction, converged, n_iter)``.

        For relay, ``n_iter`` is summed over every leg that ran, as the Rust
        decoder reports it.
        """
        return self._decode_raw(self._dec, syndrome)


class RelayBPRustDecoder(_RustDecoder):
    """Relay-BP (``relay_bp.RelayDecoder*``).

    Parameters mirror the Rust constructor; see ``relay.py`` for what the relay
    schedule means.  Note there is no ``max_iter``: the per-leg budgets
    ``pre_iter`` and ``set_max_iter`` are separate and always explicit.
    """

    _TYPES = _RELAY_TYPES

    def __init__(
        self,
        H,
        error_priors=0.01,
        dtype: str = "f64",
        alpha: float | None = None,
        alpha_iteration_scaling_factor: float = 1.0,
        gamma0: float | None = 0.1,
        pre_iter: int = 80,
        num_sets: int = 300,
        set_max_iter: int = 60,
        gamma_dist_interval=(-0.24, 0.66),
        explicit_gammas=None,
        stop_nconv: int = 1,
        stopping_criterion: str = "nconv",
        seed: int = 0,
        data_scale_value: float | None = None,
        max_data_value: float | None = None,
    ):
        super().__init__(H, error_priors, dtype, dict(
            alpha=alpha,
            alpha_iteration_scaling_factor=alpha_iteration_scaling_factor,
            gamma0=gamma0,
            pre_iter=pre_iter,
            num_sets=num_sets,
            set_max_iter=set_max_iter,
            # TOML has no tuples; the binding wants (low, high).
            gamma_dist_interval=tuple(gamma_dist_interval),
            explicit_gammas=(None if explicit_gammas is None
                             else np.asarray(explicit_gammas, dtype=np.float64)),
            stop_nconv=stop_nconv,
            stopping_criterion=stopping_criterion,
            seed=seed,
            data_scale_value=data_scale_value,
            max_data_value=max_data_value,
        ))


class MinSumBPRustDecoder(_RustDecoder):
    """Plain min-sum BP (``relay_bp.MinSumBPDecoder*``).

    ``gamma0=None`` is memory-free min-sum (msl-bp in the paper); a value gives
    every variable the same memory strength (mem-bp).
    """

    _TYPES = _MIN_SUM_TYPES

    def __init__(
        self,
        H,
        error_priors=0.01,
        dtype: str = "f64",
        max_iter: int = 200,
        alpha: float | None = None,
        alpha_iteration_scaling_factor: float = 1.0,
        gamma0: float | None = None,
        data_scale_value: float | None = None,
        max_data_value: float | None = None,
        int_bits: int | None = None,
        frac_bits: int | None = None,
    ):
        super().__init__(H, error_priors, dtype, dict(
            max_iter=max_iter,
            alpha=alpha,
            alpha_iteration_scaling_factor=alpha_iteration_scaling_factor,
            gamma0=gamma0,
            data_scale_value=data_scale_value,
            max_data_value=max_data_value,
            int_bits=int_bits,
            frac_bits=frac_bits,
        ))
