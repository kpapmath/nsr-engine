"""Typed, opt-in settings for neural discovery beyond 0.11.0.

``NSREngine(neural_config=None)`` (the default) runs the 0.11.0 path
unchanged. Every stage below is off unless its section is enabled, so each
can be switched independently and compared against the baseline.

All budgets are explicit: *iterations* are outer solver steps, which differ
from residual evaluations, Jacobian evaluations and LP solves. The fit
reports each of those separately.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from typing import Any


@dataclass(frozen=True)
class RecorderConfig:
    """Stage 1: record every candidate evaluation before Pareto pruning.

    ``path`` writes JSON lines (one header line, then one line per record).
    ``max_records`` bounds memory and disk use; records past it are counted
    and dropped. No raw observations are stored unless ``store_rows``.
    """

    enabled: bool = False
    path: str | None = None
    max_records: int = 20000
    store_rows: bool = False


@dataclass(frozen=True)
class ProgressiveConfig:
    """Stage 2: budgeted promotion of coefficient fits before pruning.

    ``screen_iterations`` is the cheap stage for every new structure. Each
    entry of ``stage_iterations`` is a later stage that receives a smaller
    subset: ``stage_fractions[k]`` of the valid structures, at least
    ``stage_min[k]``. Stage 0 promotion runs inside every batch before the
    policy update; later stages run once after the search, before the final
    Pareto pruning.
    """

    enabled: bool = False
    screen_iterations: int = 2
    stage_iterations: tuple[int, ...] = (10, 30, 100)
    stage_fractions: tuple[float, ...] = (0.25, 0.10, 0.04)
    stage_min: tuple[int, ...] = (2, 4, 4)
    within_batch: bool = True
    exploration_fraction: float = 0.25
    diverse_fraction: float = 0.25
    size_bands: int = 4
    multistart: int = 2
    least_squares_init: bool = True
    least_squares_nfev: int = 20
    max_solver_evaluations: int | None = None
    max_wall_seconds: float | None = None


@dataclass(frozen=True)
class DomainConfig:
    """Stage 3: domain reasoning, data-scaled starts, optional normalization.

    ``generation_masks`` masks a leaf whose completion makes a subtree
    provably invalid on some training row for every parameter value.
    ``prefit_check`` rejects such completed trees before fitting.
    ``scaled_starts`` adds deterministic, data-scaled, domain-compatible
    starts. ``normalize`` rescales features and target by powers of two
    internally and inlines the inverse into the exported expression.
    ``drop_constant_features`` masks columns that are constant on the
    training rows.
    """

    enabled: bool = False
    generation_masks: bool = True
    prefit_check: bool = True
    scaled_starts: bool = True
    normalize: bool = False
    drop_constant_features: bool = True


@dataclass(frozen=True)
class ExplorationConfig:
    """Stage 4: diversity metrics, adaptive entropy, novelty and replay.

    The training reward is
    ``-log(eps + E) - lambda * nodes + novelty_weight * novelty`` with
    ``novelty = min(novelty_cap, 1 / sqrt(times the structure was seen))``.
    Novelty and entropy never enter final scoring.
    """

    enabled: bool = False
    window: int = 4
    adaptive_entropy: bool = True
    entropy_min: float = 1e-3
    entropy_max: float = 0.1
    entropy_factor: float = 1.5
    low_novelty: float = 0.3
    high_novelty: float = 0.6
    novelty_weight: float = 0.1
    novelty_cap: float = 1.0
    replay_size: int = 32
    replay_per_band: int = 8
    replay_batch: int = 8
    replay_weight: float = 0.1
    restarts: int = 1
    curriculum: bool = False
    curriculum_start_depth: int = 3
    curriculum_full_probability: float = 0.1


@dataclass(frozen=True)
class ContextConfig:
    """Stage 5: a Deep Sets encoder of the training data conditions the policy."""

    enabled: bool = False
    max_rows: int = 256
    width: int = 32
    feature_tokens: bool = True
    pretrained: str | None = None


@dataclass(frozen=True)
class DecompositionConfig:
    """Stage 6: the controller may split a slot into numerical subproblems.

    ``splits`` are fractions of the remaining token budget given to the first
    child. ``child_fit_nfev`` bounds the auxiliary fit of a first child to
    its provisional target.
    """

    enabled: bool = False
    operators: tuple[str, ...] = ("+", "-", "*", "/")
    splits: tuple[float, ...] = (0.25, 0.5, 0.75)
    child_fit_nfev: int = 12
    max_rows: int = 512


@dataclass(frozen=True)
class NeuralDiscoveryConfig:
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    progressive: ProgressiveConfig = field(default_factory=ProgressiveConfig)
    domain: DomainConfig = field(default_factory=DomainConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    decomposition: DecompositionConfig = field(default_factory=DecompositionConfig)

    @property
    def guided(self) -> bool:
        """Whether any stage that changes the search is enabled."""
        return any(getattr(self, name).enabled for name in
                   ("progressive", "domain", "exploration", "context", "decomposition"))

    def validate(self) -> "NeuralDiscoveryConfig":
        p, e = self.progressive, self.exploration
        c, k = self.context, self.decomposition
        if self.recorder.max_records < 0:
            raise ValueError("recorder.max_records must be nonnegative")
        if (p.screen_iterations < 0 or not p.stage_iterations
                or any(not isinstance(v, int) or v < 1 for v in p.stage_iterations)
                or len(p.stage_fractions) != len(p.stage_iterations)
                or len(p.stage_min) != len(p.stage_iterations)
                or any(not 0 < v <= 1 for v in p.stage_fractions)
                or any(v < 0 for v in p.stage_min)):
            raise ValueError("progressive stages need positive iterations and matching "
                             "fractions in (0, 1] and nonnegative minimums")
        if (not 0 <= p.exploration_fraction <= 1 or not 0 <= p.diverse_fraction <= 1
                or p.exploration_fraction + p.diverse_fraction > 1 or p.size_bands < 1
                or p.multistart < 1 or p.least_squares_nfev < 1):
            raise ValueError("invalid progressive promotion settings")
        if p.max_solver_evaluations is not None and p.max_solver_evaluations < 1:
            raise ValueError("max_solver_evaluations must be positive")
        if p.max_wall_seconds is not None and not p.max_wall_seconds > 0:
            raise ValueError("max_wall_seconds must be positive")
        if not (0 < e.entropy_min <= e.entropy_max and e.entropy_factor > 1
                and 0 <= e.low_novelty < e.high_novelty <= 1 and e.novelty_weight >= 0
                and e.novelty_cap >= 0 and e.replay_size >= 0 and e.replay_batch >= 0
                and e.replay_weight >= 0 and e.restarts >= 1 and e.window >= 1
                and e.curriculum_start_depth >= 1 and e.replay_per_band >= 1
                and 0 <= e.curriculum_full_probability <= 1):
            raise ValueError("invalid exploration settings")
        if c.max_rows < 2 or c.width < 4:
            raise ValueError("context needs max_rows >= 2 and width >= 4")
        if (not set(k.operators) <= {"+", "-", "*", "/"} or not k.operators
                or not k.splits or any(not 0 < s < 1 for s in k.splits)
                or k.child_fit_nfev < 2 or k.max_rows < 2):
            raise ValueError("decomposition needs operators among + - * /, splits in (0, 1)")
        for value in asdict(self).values():
            for item in value.values():
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError("configuration values must be finite")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NeuralDiscoveryConfig":
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown sections {sorted(unknown)}")
        parts = {}
        for f in fields(cls):
            section = f.default_factory()  # type: ignore[misc]
            given = dict(data.get(f.name, {}))
            for key, value in list(given.items()):
                if isinstance(value, list):
                    given[key] = tuple(value)
            parts[f.name] = replace(section, **given)
        return cls(**parts).validate()

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]


def enable(*stages: str, **overrides: Any) -> NeuralDiscoveryConfig:
    """Config with the named sections enabled, e.g. ``enable("progressive", "domain")``.

    ``overrides`` replace fields per section: ``progressive={"multistart": 3}``.
    """
    config = NeuralDiscoveryConfig()
    names = {f.name for f in fields(config)}
    unknown = (set(stages) | set(overrides)) - names
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}")
    parts = {}
    for name in names:
        section = getattr(config, name)
        update = dict(overrides.get(name, {}))
        if name in stages:
            update["enabled"] = True
        parts[name] = replace(section, **update) if update else section
    return NeuralDiscoveryConfig(**parts).validate()


def as_config(value: Any) -> NeuralDiscoveryConfig | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return NeuralDiscoveryConfig.from_dict(value)
    if is_dataclass(value) and isinstance(value, NeuralDiscoveryConfig):
        return value.validate()
    raise TypeError("neural_config must be a NeuralDiscoveryConfig, a dict or None")
