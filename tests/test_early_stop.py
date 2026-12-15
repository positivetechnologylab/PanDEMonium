"""Bit-exactness and work reduction for PerturbationEnsemble(..., early_stop=True)."""

import importlib.util

import numpy as np
import pytest

from perturbation_bp.config import load_config
from perturbation_bp.decoders import dem_to_matrices
from perturbation_bp.ensemble import PerturbationEnsemble, build_runner

from conftest import surface_circuit, write_config

HAS_RELAY_BP = importlib.util.find_spec("relay_bp") is not None
HAS_LDPC = importlib.util.find_spec("ldpc") is not None


def _surface_problem(p: float = 0.012, distance: int = 5, n_shots: int = 80, seed: int = 11):
    circuit = surface_circuit(p, distance=distance)
    dem = circuit.detector_error_model(decompose_errors=False)
    H, priors, _ = dem_to_matrices(dem)
    dets = circuit.compile_detector_sampler(seed=seed).sample(n_shots).astype(np.uint8)
    # Include an all-zero syndrome and a few extra synthetic shots to cover edge cases.
    zero = np.zeros((1, H.shape[0]), dtype=np.uint8)
    return H, priors, np.vstack([zero, dets])


def _assert_bit_exact(full_dec, fast_dec):
    assert fast_dec.winner == full_dec.winner
    assert fast_dec.iterations == full_dec.iterations
    assert fast_dec.valid is full_dec.valid
    assert fast_dec.converged is full_dec.converged
    assert np.array_equal(fast_dec.correction, full_dec.correction)


@pytest.mark.parametrize("spec", [
    {"backend": "numpy", "method": "min_sum", "alpha": 0.9, "max_iter": 40},
    {"backend": "numpy", "method": "sum_product", "max_iter": 40},
    {"backend": "numpy", "method": "min_sum", "alpha": 0.9, "max_iter": 12, "osd_order": 0},
])
@pytest.mark.parametrize("seed", [1, 7])
def test_numpy_early_stop_is_bit_exact(spec, seed):
    H, priors, dets = _surface_problem(p=0.015, distance=3, n_shots=60, seed=10 + seed)
    full = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=True)

    full_work = fast_work = 0
    saw_win = saw_tie_or_nonconv = 0
    for s in dets:
        df = full.decode(s)
        de = fast.decode(s)
        _assert_bit_exact(df, de)
        full_work += int(df.member_iterations.sum())
        fast_work += int(de.member_iterations.sum())
        saw_win += int(df.valid)
        saw_tie_or_nonconv += int(not df.converged or int((df.member_iterations == df.iterations).sum()) > 1)

    assert saw_win > 0 and saw_tie_or_nonconv > 0
    assert fast_work < full_work


@pytest.mark.skipif(not HAS_LDPC, reason="the ldpc package is not installed")
@pytest.mark.parametrize("osd_order", [-1, 0])
@pytest.mark.parametrize("seed", [1, 5])
def test_ldpc_early_stop_is_bit_exact(osd_order, seed):
    H, priors, dets = _surface_problem(p=0.015, distance=5, n_shots=60, seed=20 + seed)
    spec = {"backend": "ldpc", "method": "min_sum", "alpha": 0.9, "max_iter": 30, "osd_order": osd_order}
    full = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=True)

    full_work = fast_work = 0
    saw_non_bp_conv = 0
    for s in dets:
        df = full.decode(s)
        de = fast.decode(s)
        _assert_bit_exact(df, de)
        full_work += int(df.member_iterations.sum())
        fast_work += int(de.member_iterations.sum())
        saw_non_bp_conv += int(not df.converged)

    assert saw_non_bp_conv > 0
    assert fast_work < full_work


@pytest.mark.skipif(not HAS_RELAY_BP, reason="the Rust relay_bp package is not installed")
@pytest.mark.parametrize("spec", [
    {"backend": "minsum_rust", "dtype": "f64", "max_iter": 50, "alpha": 0.9},
    {"backend": "minsum_rust", "dtype": "f32", "max_iter": 50, "gamma0": 0.2},
    {"backend": "minsum_rust", "dtype": "i16", "max_iter": 40, "data_scale_value": 8.0, "max_data_value": 65535.0},
])
@pytest.mark.parametrize("seed", [1, 3])
def test_minsum_rust_early_stop_is_bit_exact(spec, seed):
    H, priors, dets = _surface_problem(p=0.015, distance=5, n_shots=60, seed=30 + seed)
    full = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=True)

    full_work = fast_work = 0
    saw_nonconv = 0
    for s in dets:
        df = full.decode(s)
        de = fast.decode(s)
        _assert_bit_exact(df, de)
        full_work += int(df.member_iterations.sum())
        fast_work += int(de.member_iterations.sum())
        saw_nonconv += int(not df.valid)

    assert saw_nonconv > 0
    assert fast_work < full_work


@pytest.mark.skipif(not HAS_RELAY_BP, reason="the Rust relay_bp package is not installed")
@pytest.mark.parametrize("seed", [1, 4])
@pytest.mark.parametrize("dtype", ["f64", "f32"])
def test_relay_rust_nconv1_early_stop_is_bit_exact(seed, dtype):
    # Small pre_iter forces shots into relay num_sets tiers as well as pre_iter buckets.
    H, priors, dets = _surface_problem(p=0.025, distance=5, n_shots=80, seed=40 + seed)
    spec = {
        "backend": "relay_rust",
        "dtype": dtype,
        "gamma0": 0.15,
        "pre_iter": 10,
        "set_max_iter": 6,
        "num_sets": 120,
        "stop_nconv": 1,
        "seed": 0,
    }
    full = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=6, perturb_size=2e-2, seed=seed, early_stop=True)

    full_work = fast_work = 0
    saw_pre = saw_relay = saw_nonconv = 0
    for s in dets:
        df = full.decode(s)
        de = fast.decode(s)
        _assert_bit_exact(df, de)
        full_work += int(df.member_iterations.sum())
        fast_work += int(de.member_iterations.sum())
        if df.valid and df.iterations <= spec["pre_iter"]:
            saw_pre += 1
        elif df.valid:
            saw_relay += 1
        else:
            saw_nonconv += 1

    assert saw_pre > 0 and saw_relay > 0 and saw_nonconv > 0
    assert fast_work < full_work


@pytest.mark.skipif(not HAS_RELAY_BP, reason="the Rust relay_bp package is not installed")
def test_relay_rust_stop_nconv_gt1_falls_back_cleanly():
    H, priors, dets = _surface_problem(p=0.02, distance=3, n_shots=30, seed=55)
    spec = {
        "backend": "relay_rust",
        "gamma0": 0.15,
        "pre_iter": 10,
        "set_max_iter": 6,
        "num_sets": 30,
        "stop_nconv": 5,
        "seed": 0,
    }
    full = PerturbationEnsemble(H, priors, spec, size=4, perturb_size=1e-2, seed=2, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=4, perturb_size=1e-2, seed=2, early_stop=True)
    assert fast._strategy() == "full"
    for s in dets:
        df = full.decode(s)
        de = fast.decode(s)
        _assert_bit_exact(df, de)
        assert np.array_equal(de.member_iterations, df.member_iterations)


def test_unsupported_backend_falls_back_cleanly():
    H, priors, dets = _surface_problem(p=0.015, distance=3, n_shots=20, seed=66)
    spec = {"backend": "relay", "method": "min_sum", "pre_iter": 8, "set_max_iter": 5, "num_sets": 10, "seed": 0}
    full = PerturbationEnsemble(H, priors, spec, size=3, perturb_size=1e-2, seed=1, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=3, perturb_size=1e-2, seed=1, early_stop=True)
    assert fast._strategy() == "full"
    for s in dets:
        _assert_bit_exact(full.decode(s), fast.decode(s))


def test_early_stop_ties_and_incompatible_syndrome_edge_cases():
    # Equal-iteration tie must always pick the lowest member index; unsolvable
    # syndrome must match member 0's full-budget fallback.
    H = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)
    priors = np.array([0.05, 0.05, 0.05])
    spec = {"backend": "numpy", "method": "min_sum", "max_iter": 15}
    full = PerturbationEnsemble(H, priors, spec, size=4, perturb_size=0.0, seed=0, early_stop=False)
    fast = PerturbationEnsemble(H, priors, spec, size=4, perturb_size=0.0, seed=0, early_stop=True)

    for s in ([0, 0, 0], [1, 0, 1], [1, 1, 1]):
        syn = np.array(s, dtype=np.uint8)
        _assert_bit_exact(full.decode(syn), fast.decode(syn))


def test_config_and_build_runner_wiring(tmp_path):
    base = load_config(write_config(tmp_path / "base.toml", tmp_path, tmp_path))
    explicit_false = load_config(write_config(
        tmp_path / "false.toml", tmp_path, tmp_path,
        extra='[[setups]]\nname = "ms_es_off"\ndecoder = "ms"\nensemble_size = 3\nperturb_size = 1e-2\nearly_stop = false\n',
    ))
    enabled = load_config(write_config(
        tmp_path / "true.toml", tmp_path, tmp_path,
        extra='[[setups]]\nname = "ms_es_on"\ndecoder = "ms"\nensemble_size = 3\nperturb_size = 1e-2\nearly_stop = true\n',
    ))

    base_ens = next(s for s in base.setups if s.name == "ms_ens3")
    off_ens = next(s for s in explicit_false.setups if s.name == "ms_es_off")
    on_ens = next(s for s in enabled.setups if s.name == "ms_es_on")

    assert "early_stop" not in base_ens.ensemble
    assert off_ens.setup_id == base_ens.setup_id
    assert on_ens.ensemble["early_stop"] is True
    assert on_ens.setup_id != base_ens.setup_id

    H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    priors = np.full(3, 0.01)
    assert build_runner(H, priors, off_ens.spec, off_ens.ensemble).early_stop is False
    assert build_runner(H, priors, on_ens.spec, on_ens.ensemble).early_stop is True

    with pytest.raises(ValueError, match="only applies to ensembles"):
        load_config(write_config(
            tmp_path / "bad1.toml", tmp_path, tmp_path,
            extra='[[setups]]\nname = "bad"\ndecoder = "ms"\nearly_stop = true\n',
        ))
    with pytest.raises(ValueError, match="early_stop must be true or false"):
        load_config(write_config(
            tmp_path / "bad2.toml", tmp_path, tmp_path,
            extra='[[setups]]\nname = "bad"\ndecoder = "ms"\nensemble_size = 3\nperturb_size = 1e-2\nearly_stop = 1\n',
        ))
