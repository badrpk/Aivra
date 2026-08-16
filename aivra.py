from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from typing import Iterable


class AivraError(ValueError):
    pass


@dataclass(frozen=True)
class ModelProfile:
    name: str
    provider: str
    tasks: frozenset[str]
    context_tokens: int
    latency_ms: float
    cost_per_1k_tokens: float
    quality: float
    local: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.provider.strip():
            raise AivraError("name and provider are required")
        if self.context_tokens <= 0:
            raise AivraError("context_tokens must be positive")
        if self.latency_ms < 0 or self.cost_per_1k_tokens < 0:
            raise AivraError("latency and cost cannot be negative")
        if not 0 <= self.quality <= 1:
            raise AivraError("quality must be between 0 and 1")


@dataclass(frozen=True)
class Request:
    task: str
    input_tokens: int
    max_cost_per_1k_tokens: float | None = None
    max_latency_ms: float | None = None
    require_local: bool = False
    min_quality: float = 0.0


class Router:
    def __init__(self) -> None:
        self._models: dict[str, ModelProfile] = {}

    def register(self, profile: ModelProfile) -> None:
        if profile.name in self._models:
            raise AivraError(f"duplicate model: {profile.name}")
        self._models[profile.name] = profile

    def candidates(self, request: Request) -> list[ModelProfile]:
        if request.input_tokens < 0:
            raise AivraError("input_tokens cannot be negative")
        if request.min_quality < 0 or request.min_quality > 1:
            raise AivraError("min_quality must be between 0 and 1")

        result: list[ModelProfile] = []
        for model in self._models.values():
            if request.task not in model.tasks:
                continue
            if request.input_tokens > model.context_tokens:
                continue
            if request.require_local and not model.local:
                continue
            if model.quality < request.min_quality:
                continue
            if request.max_cost_per_1k_tokens is not None and model.cost_per_1k_tokens > request.max_cost_per_1k_tokens:
                continue
            if request.max_latency_ms is not None and model.latency_ms > request.max_latency_ms:
                continue
            result.append(model)
        return sorted(result, key=lambda m: m.name)

    @staticmethod
    def _score(model: ModelProfile, quality_weight: float, latency_weight: float, cost_weight: float) -> float:
        return (
            quality_weight * model.quality
            - latency_weight * (model.latency_ms / 1000.0)
            - cost_weight * model.cost_per_1k_tokens
        )

    def choose(
        self,
        request: Request,
        *,
        quality_weight: float = 1.0,
        latency_weight: float = 0.1,
        cost_weight: float = 0.1,
    ) -> ModelProfile:
        candidates = self.candidates(request)
        if not candidates:
            raise AivraError("no model satisfies request constraints")
        ranked = sorted(
            candidates,
            key=lambda m: (-self._score(m, quality_weight, latency_weight, cost_weight), m.name),
        )
        return ranked[0]

    def fallback_chain(self, request: Request, **weights: float) -> list[str]:
        candidates = self.candidates(request)
        return [
            m.name
            for m in sorted(
                candidates,
                key=lambda m: (-self._score(m, weights.get("quality_weight", 1.0), weights.get("latency_weight", 0.1), weights.get("cost_weight", 0.1)), m.name),
            )
        ]

    def receipt(self, request: Request, selected: ModelProfile) -> dict:
        payload = {
            "request": asdict(request),
            "selected": {
                **asdict(selected),
                "tasks": sorted(selected.tasks),
            },
            "fallback_chain": self.fallback_chain(request),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return {**payload, "sha256": sha256(canonical.encode()).hexdigest()}

    def manifest(self) -> dict:
        models = []
        for model in sorted(self._models.values(), key=lambda m: m.name):
            row = asdict(model)
            row["tasks"] = sorted(model.tasks)
            models.append(row)
        canonical = json.dumps(models, sort_keys=True, separators=(",", ":"))
        return {"models": models, "sha256": sha256(canonical.encode()).hexdigest()}


def build_router(models: Iterable[ModelProfile]) -> Router:
    router = Router()
    for model in models:
        router.register(model)
    return router


__all__ = ["AivraError", "ModelProfile", "Request", "Router", "build_router"]
