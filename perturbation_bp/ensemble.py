"""A single decoder or a perturbation ensemble, behind one ``decode`` call.

The perturbation ensemble ("best of N") runs ``N`` copies of a decoder, each on
priors perturbed by a fixed random direction, and keeps the *valid* member with
the fewest iterations.  Validity (the correction reproduces the syndrome), not
BP convergence, is the selection key so that OSD-repaired members count.

Both :class:`SingleDecoder` and :class:`PerturbationEnsemble` return a
:class:`Decoded`, so the sampler can treat every decoder setup identically.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .decoders import make_decoder
from .decoders.bp import BPDecoder


@dataclass
class Decoded:
    correction: np.ndarray
    converged: bool
    valid: bool
    # The reported iteration count.  For an ensemble: the winner's, or -- when
    # no member is valid -- the minimum over members, which is then the
    # iteration ceiling, since a member only fails after exhausting its budget.
    iterations: int
    # Ensemble only: per-member iteration counts, validity and convergence, and
    # the winning member's index (-1 when no member is valid).
    member_iterations: np.ndarray | None = None
    member_valid: np.ndarray | None = None
    member_converged: np.ndarray | None = None
    winner: int = -1
    # Ensemble only, transient: every member's correction, so the caller -- who
    # knows the true observables -- can score each member's logical outcome.
    # Not stored anywhere.
    member_corrections: list[np.ndarray] | None = None


class SingleDecoder:
    def __init__(self, H, priors, spec: dict):
        self.decoder = make_decoder(H, priors, spec)

    def decode(self, syndrome: np.ndarray) -> Decoded:
        corr, conv, n_iter = self.decoder.decode(syndrome)
        valid = bool(np.array_equal(self.decoder.syndrome_of(corr), syndrome))
        return Decoded(correction=corr, converged=bool(conv), valid=valid, iterations=int(n_iter))


# The distribution each direction is drawn from, per mechanism.  ``None`` means
# this default; configs store a distribution only when it differs, so setups
# written before distributions existed keep their fingerprints.
DEFAULT_DIST = {"kind": "uniform", "low": -1.0, "high": 1.0}


def dist_label(dist: dict | None) -> str:
    """``uniform(-1 0)`` or ``normal(0 1)``: how a distribution reads in outputs.

    No comma, so summary.csv stays splittable by cut/awk.
    """
    dist = dist or DEFAULT_DIST
    if dist["kind"] == "normal":
        return "normal(0 1)"
    return f"uniform({dist['low']:g} {dist['high']:g})"


def perturbation_directions(num_mechanisms: int, size: int, seed: int,
                            dist: dict | None = None) -> list[np.ndarray]:
    """``size`` perturbation directions, each drawn per mechanism from ``dist``.

    ``dist`` is ``{"kind": "uniform", "low": a, "high": b}`` or
    ``{"kind": "normal"}`` (standard normal); the default is ``U(-1, 1)``.

    Seeded only by ``seed``, so ensembles that differ only in perturbation
    magnitude share directions -- the magnitude is then the only thing varying.
    The same holds across uniform ranges: numpy draws ``U(a, b)`` as
    ``a + (b - a) * U(0, 1)`` from one stream, so at a given seed every range is
    an exact affine map of the same draws.  The directions are drawn in order,
    so a smaller ensemble's directions are a prefix of a larger one's: its
    members are exactly the larger ensemble's first members, which is what lets
    smaller ensembles be reconstructed from recorded per-member results
    (``paired.sub_ensemble``).
    """
    dist = dist or DEFAULT_DIST
    rng = np.random.default_rng(seed)
    if dist["kind"] == "uniform":
        return [rng.uniform(dist["low"], dist["high"], size=num_mechanisms) for _ in range(size)]
    if dist["kind"] == "normal":
        return [rng.standard_normal(num_mechanisms) for _ in range(size)]
    raise ValueError(f"unknown perturbation distribution {dist['kind']!r}")


# Tiered iteration budgets for BP backends and relay pre-iterations, and
# tiered set budgets for relay_rust when no member converges in pre_iter.
_BP_TIERS = (8, 32, 128, 512)
_RELAY_SET_TIERS = (2, 8, 30, 100)


class PerturbationEnsemble:
    """``size`` decoders on priors ``clip(priors + perturb_size * u_j)``.

    The directions ``u_j`` are drawn once (see :func:`perturbation_directions`)
    and fixed for every shot.

    When ``early_stop`` is ``True``, supported backends avoid running every
    member to the full iteration budget once a valid member converges, while
    guaranteeing bit-exact identical ``(winner, iterations, valid, converged,
    correction)`` to ``early_stop=False``:

    * ``numpy``, ``minsum_rust``, and ``ldpc`` (including the BP stage when
      ``osd_order >= 0``): tiered iteration budgets with dynamic cap shrinking
      (``best_iter - 1`` once any member BP-converges).
    * ``relay_rust`` with ``stop_nconv == 1`` and ``stopping_criterion == "nconv"``:
      tiered ``pre_iter`` budgets up to ``pre_iter`` with dynamic cap shrinking,
      followed by ``num_sets`` tiers ``[2, 8, 30, 100, num_sets]`` shrinking
      ``S_need = (cap - pre_iter + set_max_iter - 1) // set_max_iter`` dynamically.
    * Unsupported backends (e.g. the Python ``relay`` clone, whose RNG advances
      per call) or ``relay_rust`` with ``stop_nconv > 1`` / non-``"nconv"``
      stopping: cleanly fall back to full evaluation.  In ``relay-bp``,
      ``DecodeResult.success`` reports ``num_conv >= 1`` rather than
      ``num_conv >= stop_nconv`` and ``RelayDecoder`` has no total-iteration
      cap, so exact ``early_stop`` for ``stop_nconv > 1`` awaits an upstream
      ``max_total_iterations`` / ``num_conv`` hook in ``relay-bp``.
    """

    def __init__(self, H, priors, spec: dict, size: int, perturb_size: float, seed: int,
                 dist: dict | None = None, early_stop: bool = False):
        self.members = [
            make_decoder(H, np.clip(priors + perturb_size * u, 1e-12, 1 - 1e-12), spec)
            for u in perturbation_directions(len(priors), size, seed, dist)
        ]
        self.early_stop = bool(early_stop)
        self._cap_cache: OrderedDict[tuple[int, tuple], object] = OrderedDict()
        self._cap_cache_max = max(64, 8 * len(self.members))

    def _strategy(self) -> str:
        if not self.early_stop or not self.members:
            return "full"
        first = self.members[0]
        first_cls = type(first)
        if not all(type(m) is first_cls for m in self.members):
            return "full"
        if first_cls is BPDecoder:
            return "bp"
        mod, name = first_cls.__module__, first_cls.__name__
        if mod.endswith(".ldpc_backend") and name == "LdpcBPDecoder":
            return "bp"
        if mod.endswith(".relay_rust") and name == "MinSumBPRustDecoder":
            return "minsum_rust"
        if mod.endswith(".relay_rust") and name == "RelayBPRustDecoder":
            stop_nconv = first._kwargs.get("stop_nconv", 1)
            criterion = first._kwargs.get("stopping_criterion", "nconv")
            if stop_nconv == 1 and criterion == "nconv":
                return "relay_rust_nconv1"
        return "full"

    def _get_cached_raw(self, j: int, dec, key: tuple, **overrides):
        cache_key = (j, key)
        raw = self._cap_cache.get(cache_key)
        if raw is None:
            raw = dec._build_raw(**overrides)
            self._cap_cache[cache_key] = raw
            if len(self._cap_cache) > self._cap_cache_max:
                self._cap_cache.popitem(last=False)
        else:
            self._cap_cache.move_to_end(cache_key)
        return raw

    def _decode_bp_member(self, j: int, dec, s: np.ndarray, strategy: str,
                          run_iter: int, full_max_iter: int, run_osd: bool):
        if strategy == "minsum_rust":
            if run_iter == full_max_iter:
                return dec.decode(s)
            raw = self._get_cached_raw(j, dec, ("minsum", run_iter), max_iter=run_iter)
            return dec._decode_raw(raw, s)
        return dec.decode(s, max_iter=run_iter, run_osd=run_osd)

    def _decode_full(self, syndrome: np.ndarray) -> Decoded:
        n = len(self.members)
        iters = np.empty(n, dtype=np.int64)
        valid = np.empty(n, dtype=bool)
        converged = np.empty(n, dtype=bool)
        corrections = []
        for j, dec in enumerate(self.members):
            corr, conv, n_iter = dec.decode(syndrome)
            corrections.append(corr)
            iters[j] = n_iter
            converged[j] = conv
            valid[j] = np.array_equal(dec.syndrome_of(corr), syndrome)

        if valid.any():
            # Fewest iterations among valid members; argmin breaks ties by index.
            winner = int(np.where(valid, iters, np.iinfo(np.int64).max).argmin())
            reported = int(iters[winner])
            correction = corrections[winner]
        else:
            winner = -1
            reported = int(iters.min())
            correction = corrections[0]

        return Decoded(
            correction=correction,
            converged=bool(converged.any()),
            valid=bool(valid.any()),
            iterations=reported,
            member_iterations=iters,
            member_valid=valid,
            member_converged=converged,
            winner=winner,
            member_corrections=corrections,
        )

    @staticmethod
    def _build_decoded(
        best_iter: int | None,
        winner: int,
        winner_corr: np.ndarray | None,
        iters: np.ndarray,
        valid: np.ndarray,
        converged: np.ndarray,
        corrections: list[np.ndarray],
    ) -> Decoded:
        if best_iter is not None:
            return Decoded(
                correction=winner_corr,
                converged=bool(converged.any()),
                valid=True,
                iterations=int(best_iter),
                member_iterations=iters,
                member_valid=valid,
                member_converged=converged,
                winner=winner,
                member_corrections=corrections,
            )
        return Decoded(
            correction=corrections[0],
            converged=bool(converged.any()),
            valid=False,
            iterations=int(iters.min()),
            member_iterations=iters,
            member_valid=valid,
            member_converged=converged,
            winner=-1,
            member_corrections=corrections,
        )

    def _decode_bp_early_stop(self, syndrome: np.ndarray, strategy: str) -> Decoded:
        first = self.members[0]
        full_max_iter = (first._kwargs.get("max_iter", 200) if strategy == "minsum_rust"
                         else first.max_iter)
        if full_max_iter <= 0:
            return self._decode_full(syndrome)

        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        has_osd = getattr(first, "osd_order", -1) >= 0
        tiers = sorted({b for b in _BP_TIERS if 0 < b < full_max_iter} | {full_max_iter})

        n = len(self.members)
        iters = np.zeros(n, dtype=np.int64)
        valid = np.zeros(n, dtype=bool)
        converged = np.zeros(n, dtype=bool)
        corrections = [np.zeros(first.n, dtype=np.uint8) for _ in range(n)]

        best_iter: int | None = None
        winner = -1
        winner_corr: np.ndarray | None = None
        any_converged = False
        prev_t = 0

        for t in tiers:
            is_final_tier = (t == full_max_iter)
            if any_converged and best_iter - 1 <= prev_t:
                break
            for j, dec in enumerate(self.members):
                if any_converged:
                    cap = best_iter - 1
                    if cap <= prev_t:
                        break
                    run_iter = min(t, cap)
                    run_osd = False
                elif best_iter is not None:
                    # A previous member was repaired by OSD at full_max_iter; no
                    # later member can beat it via OSD, only by BP converging.
                    run_iter = t
                    run_osd = False
                else:
                    run_iter = t
                    run_osd = is_final_tier and has_osd

                corr, conv, n_iter = self._decode_bp_member(
                    j, dec, s, strategy, run_iter, full_max_iter, run_osd
                )
                is_valid = bool(np.array_equal(dec.syndrome_of(corr), s))
                iters[j] = n_iter
                converged[j] = conv
                valid[j] = is_valid
                corrections[j] = corr

                if conv:
                    any_converged = True
                if is_valid and (best_iter is None or n_iter < best_iter):
                    best_iter = n_iter
                    winner = j
                    winner_corr = corr

            prev_t = t
            if best_iter is not None:
                break

        return self._build_decoded(best_iter, winner, winner_corr, iters, valid, converged, corrections)

    def _decode_relay_nconv1_early_stop(self, syndrome: np.ndarray) -> Decoded:
        first = self.members[0]
        pre_iter = int(first._kwargs.get("pre_iter", 80))
        num_sets = int(first._kwargs.get("num_sets", 300))
        set_max_iter = int(first._kwargs.get("set_max_iter", 60))
        if pre_iter < 0 or num_sets < 0 or (num_sets > 0 and set_max_iter <= 0):
            return self._decode_full(syndrome)

        s = np.asarray(syndrome, dtype=np.uint8).ravel()
        n = len(self.members)
        iters = np.zeros(n, dtype=np.int64)
        valid = np.zeros(n, dtype=bool)
        converged = np.zeros(n, dtype=bool)
        corrections = [np.zeros(first.n, dtype=np.uint8) for _ in range(n)]

        best_iter: int | None = None
        winner = -1
        winner_corr: np.ndarray | None = None

        # Phase 1: run cheap pre_iter buckets up to pre_iter, shrinking cap = best_iter - 1.
        if pre_iter > 0:
            pre_tiers = sorted({b for b in (4, 8, 16, 32, 64, 128, 256, 512) if 0 < b < pre_iter}
                               | {pre_iter})
            prev_t = 0
            for t in pre_tiers:
                if best_iter is not None and best_iter - 1 <= prev_t:
                    break
                for j, dec in enumerate(self.members):
                    if best_iter is not None:
                        cap = best_iter - 1
                        if cap <= prev_t:
                            break
                        run_pre = min(t, cap)
                    else:
                        run_pre = t

                    if run_pre == pre_iter and num_sets == 0:
                        corr, conv, n_iter = dec.decode(s)
                    else:
                        raw = self._get_cached_raw(
                            j, dec, ("relay_pre", run_pre), pre_iter=run_pre, num_sets=0
                        )
                        corr, conv, n_iter = dec._decode_raw(raw, s)

                    is_valid = bool(np.array_equal(dec.syndrome_of(corr), s))
                    iters[j] = n_iter
                    converged[j] = conv
                    valid[j] = is_valid
                    corrections[j] = corr

                    if is_valid and (best_iter is None or n_iter < best_iter):
                        best_iter = n_iter
                        winner = j
                        winner_corr = corr

                prev_t = t
                if best_iter is not None:
                    break

        # Phase 2: if none converged inside pre_iter, advance num_sets tiers.
        if best_iter is None and num_sets > 0:
            set_tiers = sorted({min(t, num_sets) for t in (*_RELAY_SET_TIERS, num_sets) if t > 0})
            prev_s = 0
            for s_tier in set_tiers:
                if best_iter is not None:
                    cap = best_iter - 1
                    s_need = max(0, (cap - pre_iter + set_max_iter - 1) // set_max_iter)
                    if s_need <= prev_s:
                        break
                for j, dec in enumerate(self.members):
                    if best_iter is not None:
                        cap = best_iter - 1
                        s_need = max(0, (cap - pre_iter + set_max_iter - 1) // set_max_iter)
                        if s_need <= prev_s:
                            break
                        s_run = min(s_tier, s_need)
                    else:
                        s_run = s_tier

                    if s_run == num_sets:
                        corr, conv, n_iter = dec.decode(s)
                    else:
                        raw = self._get_cached_raw(
                            j, dec, ("relay_sets", s_run), pre_iter=pre_iter, num_sets=s_run
                        )
                        corr, conv, n_iter = dec._decode_raw(raw, s)

                    is_valid = bool(np.array_equal(dec.syndrome_of(corr), s))
                    iters[j] = n_iter
                    converged[j] = conv
                    valid[j] = is_valid
                    corrections[j] = corr

                    if is_valid and (best_iter is None or n_iter < best_iter):
                        best_iter = n_iter
                        winner = j
                        winner_corr = corr

                prev_s = s_tier
                if best_iter is not None:
                    break

        return self._build_decoded(best_iter, winner, winner_corr, iters, valid, converged, corrections)

    def decode(self, syndrome: np.ndarray) -> Decoded:
        strategy = self._strategy()
        if strategy == "full":
            return self._decode_full(syndrome)
        if strategy in ("bp", "minsum_rust"):
            return self._decode_bp_early_stop(syndrome, strategy)
        if strategy == "relay_rust_nconv1":
            return self._decode_relay_nconv1_early_stop(syndrome)
        return self._decode_full(syndrome)


def build_runner(H, priors, spec: dict, ensemble: dict | None):
    """A :class:`SingleDecoder`, or a :class:`PerturbationEnsemble` if ``ensemble`` is set.

    ``ensemble`` holds ``size``, ``perturb_size`` and ``seed``, plus ``dist``
    when the distribution is not the default and ``early_stop`` when enabled.
    """
    if not ensemble:
        return SingleDecoder(H, priors, spec)
    return PerturbationEnsemble(
        H, priors, spec,
        size=ensemble["size"],
        perturb_size=ensemble["perturb_size"],
        seed=ensemble["seed"],
        dist=ensemble.get("dist"),
        early_stop=bool(ensemble.get("early_stop", False)),
    )
