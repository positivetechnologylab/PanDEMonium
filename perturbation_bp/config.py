"""Load and validate an experiment config (TOML).

See ``configs/example.toml`` for an annotated example.  The schema::

    [experiment]      name (required), output_dir = "results", seed = 0
    [circuits]        paths (required); every other key is a metadata filter
    [collection]      max_shots (required), max_errors, pieces = 1, max_batch_size,
                      mode = "unpaired"; paired only: stop_rule = "every",
                      save_shots = true, batch_seconds = 300
    [decoders.<id>]   backend (required) + that backend's constructor parameters
    [[setups]]        name, decoder (required); ensemble_size, perturb_size, seed,
                      perturb_dist = "uniform", perturb_range = [-1, 1],
                      early_stop = false

A *decoder* says how to decode once; a *setup* is what gets benchmarked -- a
decoder alone, or that decoder wrapped in a perturbation ensemble.  Every setup
runs on every selected circuit.

An ensemble member's priors are ``priors + perturb_size * u``, with ``u`` drawn
per mechanism from ``perturb_dist``: ``"uniform"`` on ``perturb_range``, or
``"normal"`` (the standard normal, which takes no range).

``mode = "paired"`` makes every setup decode the *same* shots and keeps a
per-shot record of each; see ``paired.py``.  ``stop_rule`` decides which shots
count towards ``max_errors`` there: ``"every"`` (all setups failed), ``"any"``,
a setup's name, or ``"shots"`` (never stop on errors).

Every table is checked for unknown keys, so a typo fails at load time rather
than being silently ignored.  Relative paths are resolved against the current
working directory (run from the repo root).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .decoders import check_spec
from .ensemble import DEFAULT_DIST

_NAME_RE = re.compile(r"[A-Za-z0-9_.+\-]+")


@dataclass(frozen=True)
class Setup:
    name: str  # unique within a config, so it alone is hashed
    decoder: str
    spec: dict = field(hash=False)  # the resolved [decoders.<decoder>] table
    # {"size", "perturb_size", "seed"} plus "dist" if not the default, or None.
    ensemble: dict | None = field(hash=False)

    @property
    def setup_id(self) -> str:
        """Fingerprint of the decoder parameters and ensemble settings."""
        blob = json.dumps({"decoder_params": self.spec, "ensemble": self.ensemble}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def metadata(self) -> dict:
        """What identifies this setup in sinter's ``json_metadata``.

        The fingerprint, not the full parameters, keeps sinter's progress
        printout readable.  It still means that changing a parameter while
        keeping the setup name gives a different sinter task instead of silently
        mixing old and new statistics.
        """
        return {"setup": self.name, "setup_id": self.setup_id}


# Keys a setup adds to a task's json_metadata; circuit metadata may not use them.
SETUP_KEYS = ("setup", "setup_id")


@dataclass(frozen=True)
class Config:
    path: Path
    name: str
    output_dir: Path
    seed: int
    circuit_paths: list[str]
    circuit_filters: dict
    max_shots: int
    max_errors: int | None
    pieces: int
    max_batch_size: int | None
    decoders: dict[str, dict]
    setups: list[Setup]
    mode: str = "unpaired"
    stop_rule: str = "every"
    save_shots: bool = True
    batch_seconds: float = 300.0

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.name

    @property
    def paired(self) -> bool:
        return self.mode == "paired"

    @property
    def paired_id(self) -> str:
        """Fingerprint of everything a paired task measures.

        Every setup's name and parameters, plus the stop rule (which decides what
        sinter's ``errors`` column counts).  ``save_shots`` and ``batch_seconds``
        are left out: they change how data is stored, not what it means.
        """
        blob = json.dumps({"setups": [[s.name, s.setup_id] for s in self.setups],
                           "stop_rule": self.stop_rule}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _table(cfg: dict, key: str, allowed: set[str], required: set[str] = frozenset()) -> dict:
    table = cfg.get(key, {})
    if not isinstance(table, dict):
        raise ValueError(f"[{key}] must be a table")
    unknown = set(table) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)} in [{key}]; allowed: {sorted(allowed)}")
    missing = set(required) - set(table)
    if missing:
        raise ValueError(f"[{key}] is missing {sorted(missing)}")
    return table


def _positive_int(value, what: str, allow_none: bool = False):
    if value is None and allow_none:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return value


def parse_experiment(cfg: dict) -> tuple[str, Path, int]:
    """``[experiment]`` -> ``(name, output_dir, seed)``; shared with replay configs."""
    exp = _table(cfg, "experiment", {"name", "output_dir", "seed"}, {"name"})
    name = exp["name"]
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f"[experiment] name must match {_NAME_RE.pattern}, got {name!r}")
    seed = exp.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"[experiment] seed must be an integer, got {seed!r}")
    return name, Path(exp.get("output_dir", "results")), seed


def _perturb_dist(s: dict, where: str) -> dict | None:
    """A setup's perturbation distribution, or ``None`` for the default ``U(-1, 1)``.

    The default is never stored, written out or left implicit alike, so it
    leaves ``setup_id`` exactly as it was before distributions existed.
    """
    kind = s.get("perturb_dist", "uniform")
    if kind == "normal":
        if "perturb_range" in s:
            raise ValueError(f"{where}: perturb_dist = 'normal' is the standard normal "
                             "and takes no perturb_range")
        return {"kind": "normal"}
    if kind != "uniform":
        raise ValueError(f"{where}: perturb_dist must be 'uniform' or 'normal', got {kind!r}")
    bounds = s.get("perturb_range", [DEFAULT_DIST["low"], DEFAULT_DIST["high"]])
    if (not isinstance(bounds, list) or len(bounds) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in bounds)
            or bounds[0] >= bounds[1]):
        raise ValueError(f"{where}: perturb_range must be [low, high] with low < high, got {bounds!r}")
    dist = {"kind": "uniform", "low": float(bounds[0]), "high": float(bounds[1])}
    return None if dist == DEFAULT_DIST else dist


def parse_setups(cfg: dict, seed: int) -> tuple[dict, list[Setup]]:
    """``[decoders.<id>]`` and ``[[setups]]`` -> ``(decoders, setups)``; shared with replay."""
    decoders = cfg.get("decoders", {})
    if not decoders:
        raise ValueError("no [decoders.<id>] tables defined")
    for dec_id, spec in decoders.items():
        if not isinstance(spec, dict):
            raise ValueError(f"[decoders.{dec_id}] must be a table")
        try:
            check_spec(spec)
        except ValueError as e:
            raise ValueError(f"[decoders.{dec_id}]: {e}") from None

    raw_setups = cfg.get("setups", [])
    if not raw_setups:
        raise ValueError("no [[setups]] defined")
    setups, seen = [], set()
    for i, s in enumerate(raw_setups):
        where = f"[[setups]] #{i + 1}"
        unknown = set(s) - {"name", "decoder", "ensemble_size", "perturb_size", "seed",
                            "perturb_dist", "perturb_range", "early_stop"}
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
        sname = s.get("name")
        if not isinstance(sname, str) or not _NAME_RE.fullmatch(sname):
            raise ValueError(f"{where}: name must match {_NAME_RE.pattern}, got {sname!r}")
        if sname in seen:
            raise ValueError(f"{where}: duplicate setup name {sname!r}")
        seen.add(sname)
        dec_id = s.get("decoder")
        if dec_id not in decoders:
            raise ValueError(f"{where} ({sname}): decoder {dec_id!r} is not a [decoders.<id>] table")

        ensemble = None
        if "ensemble_size" in s or "perturb_size" in s:
            if "ensemble_size" not in s or "perturb_size" not in s:
                raise ValueError(f"{where} ({sname}): ensemble_size and perturb_size go together")
            size = _positive_int(s["ensemble_size"], f"{where} ensemble_size")
            perturb = s["perturb_size"]
            if not isinstance(perturb, (int, float)) or isinstance(perturb, bool) or perturb < 0:
                raise ValueError(f"{where} ({sname}): perturb_size must be a number >= 0")
            ensemble = {"size": size, "perturb_size": float(perturb), "seed": s.get("seed", seed)}
            dist = _perturb_dist(s, f"{where} ({sname})")
            if dist is not None:
                ensemble["dist"] = dist
            early_stop = s.get("early_stop", False)
            if not isinstance(early_stop, bool):
                raise ValueError(f"{where} ({sname}): early_stop must be true or false, got {early_stop!r}")
            if early_stop:
                ensemble["early_stop"] = True
        else:
            for key in ("perturb_dist", "perturb_range", "seed", "early_stop"):
                if key in s:
                    raise ValueError(f"{where} ({sname}): {key} only applies to ensembles")

        setups.append(Setup(name=sname, decoder=dec_id, spec=dict(decoders[dec_id]), ensemble=ensemble))
    return dict(decoders), setups


def load_config(path) -> Config:
    path = Path(path)
    with open(path, "rb") as f:
        cfg = tomllib.load(f)

    unknown = set(cfg) - {"experiment", "circuits", "collection", "decoders", "setups"}
    if unknown:
        raise ValueError(f"unknown section(s) {sorted(unknown)}")

    name, output_dir, seed = parse_experiment(cfg)

    circuits = dict(cfg.get("circuits", {}))
    paths = circuits.pop("paths", None)
    if isinstance(paths, str):
        paths = [paths]
    if not paths or not all(isinstance(p, str) for p in paths):
        raise ValueError("[circuits] paths must be a non-empty list of paths")

    col = _table(cfg, "collection",
                 {"max_shots", "max_errors", "pieces", "max_batch_size",
                  "mode", "stop_rule", "save_shots", "batch_seconds"},
                 {"max_shots"})

    decoders, setups = parse_setups(cfg, seed)
    seen = {s.name for s in setups}

    mode = col.get("mode", "unpaired")
    if mode not in ("unpaired", "paired"):
        raise ValueError(f"[collection] mode must be 'unpaired' or 'paired', got {mode!r}")
    paired_only = {"stop_rule", "save_shots", "batch_seconds"} & set(col)
    if mode == "unpaired" and paired_only:
        raise ValueError(f"[collection] {sorted(paired_only)} only apply with mode = 'paired'")

    stop_rule = col.get("stop_rule", "every")
    if stop_rule not in ("every", "any", "shots") and stop_rule not in seen:
        raise ValueError(f"[collection] stop_rule must be 'every', 'any', 'shots' or a setup "
                         f"name, got {stop_rule!r}")
    if stop_rule == "shots" and col.get("max_errors") is not None:
        raise ValueError("[collection] stop_rule = 'shots' never stops on errors, "
                         "so max_errors cannot be set with it")
    save_shots = col.get("save_shots", True)
    if not isinstance(save_shots, bool):
        raise ValueError(f"[collection] save_shots must be true or false, got {save_shots!r}")
    batch_seconds = col.get("batch_seconds", 300)
    if not isinstance(batch_seconds, (int, float)) or isinstance(batch_seconds, bool) or batch_seconds <= 0:
        raise ValueError(f"[collection] batch_seconds must be a positive number, got {batch_seconds!r}")

    return Config(
        path=path,
        name=name,
        output_dir=output_dir,
        seed=seed,
        circuit_paths=list(paths),
        circuit_filters=circuits,
        max_shots=_positive_int(col["max_shots"], "[collection] max_shots"),
        max_errors=_positive_int(col.get("max_errors"), "[collection] max_errors", allow_none=True),
        pieces=_positive_int(col.get("pieces", 1), "[collection] pieces"),
        max_batch_size=_positive_int(col.get("max_batch_size"), "[collection] max_batch_size", allow_none=True),
        decoders=dict(decoders),
        setups=setups,
        mode=mode,
        stop_rule=stop_rule,
        save_shots=save_shots,
        batch_seconds=float(batch_seconds),
    )
