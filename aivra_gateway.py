from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import os
import time
import uuid
from typing import Any, Protocol

from aivra import (
    AivraError,
    ModelProfile,
    Request,
    Router,
)


class GatewayError(RuntimeError):
    pass


@dataclass(frozen=True)
class QuotaState:
    provider: str
    model: str
    free_tokens_remaining: int = 0
    reset_at: int | None = None
    rpm_remaining: int | None = None
    tpm_remaining: int | None = None
    healthy: bool = True

    def __post_init__(self) -> None:
        if self.free_tokens_remaining < 0:
            raise GatewayError(
                "free_tokens_remaining cannot be negative"
            )


@dataclass(frozen=True)
class GatewayRequest:
    shmry_account_id: str
    task: str
    prompt: str
    input_tokens: int
    policy: str = "balanced"
    min_quality: float = 0.0
    max_cost_per_1k_tokens: float | None = None
    max_latency_ms: float | None = None
    require_local: bool = False

    def __post_init__(self) -> None:
        if not self.shmry_account_id.strip():
            raise GatewayError(
                "shmry_account_id is required"
            )

        if self.policy not in {
            "balanced",
            "quality_first",
            "lowest_cost",
            "free_first",
            "local_first",
        }:
            raise GatewayError(
                f"unsupported policy: {self.policy}"
            )


@dataclass(frozen=True)
class ProviderUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        if min(
            self.input_tokens,
            self.output_tokens,
            self.cached_tokens,
        ) < 0:
            raise GatewayError(
                "usage tokens cannot be negative"
            )


@dataclass(frozen=True)
class ProviderResult:
    text: str
    provider: str
    model: str
    usage: ProviderUsage
    latency_ms: float
    upstream_cost: float
    status: str = "ok"

    def __post_init__(self) -> None:
        if self.latency_ms < 0:
            raise GatewayError(
                "latency cannot be negative"
            )

        if self.upstream_cost < 0:
            raise GatewayError(
                "upstream_cost cannot be negative"
            )


class ProviderAdapter(Protocol):
    provider_id: str

    def execute(
        self,
        *,
        model: ModelProfile,
        prompt: str,
        request_id: str,
    ) -> ProviderResult:
        ...


class GeminiAdapter:
    provider_id = "gemini"

    def __init__(
        self,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        transport=None,
    ) -> None:
        self.api_key_env = api_key_env
        self.transport = transport

    def _api_key(self) -> str:
        value = os.environ.get(
            self.api_key_env,
            "",
        ).strip()

        if not value:
            raise GatewayError(
                "Gemini provider is not configured"
            )

        return value

    def execute(
        self,
        *,
        model: ModelProfile,
        prompt: str,
        request_id: str,
    ) -> ProviderResult:
        api_key = self._api_key()

        if self.transport is None:
            raise GatewayError(
                "Gemini transport is not configured"
            )

        started = time.monotonic()

        try:
            response = self.transport(
                api_key=api_key,
                model=model.name,
                prompt=prompt,
                request_id=request_id,
            )
        except Exception as exc:
            raise GatewayError(
                "Gemini request failed"
            ) from exc

        elapsed = (
            time.monotonic() - started
        ) * 1000.0

        return ProviderResult(
            text=str(
                response.get("text", "")
            ),
            provider=self.provider_id,
            model=model.name,
            usage=ProviderUsage(
                input_tokens=int(
                    response.get(
                        "input_tokens",
                        0,
                    )
                ),
                output_tokens=int(
                    response.get(
                        "output_tokens",
                        0,
                    )
                ),
                cached_tokens=int(
                    response.get(
                        "cached_tokens",
                        0,
                    )
                ),
            ),
            latency_ms=float(
                response.get(
                    "latency_ms",
                    elapsed,
                )
            ),
            upstream_cost=float(
                response.get(
                    "upstream_cost",
                    0.0,
                )
            ),
        )


class LocalAdapter:
    provider_id = "local"

    def __init__(
        self,
        *,
        transport=None,
    ) -> None:
        self.transport = transport

    def execute(
        self,
        *,
        model: ModelProfile,
        prompt: str,
        request_id: str,
    ) -> ProviderResult:
        if self.transport is None:
            raise GatewayError(
                "local transport is not configured"
            )

        started = time.monotonic()

        response = self.transport(
            model=model.name,
            prompt=prompt,
            request_id=request_id,
        )

        elapsed = (
            time.monotonic() - started
        ) * 1000.0

        return ProviderResult(
            text=str(
                response.get("text", "")
            ),
            provider=self.provider_id,
            model=model.name,
            usage=ProviderUsage(
                input_tokens=int(
                    response.get(
                        "input_tokens",
                        0,
                    )
                ),
                output_tokens=int(
                    response.get(
                        "output_tokens",
                        0,
                    )
                ),
                cached_tokens=int(
                    response.get(
                        "cached_tokens",
                        0,
                    )
                ),
            ),
            latency_ms=float(
                response.get(
                    "latency_ms",
                    elapsed,
                )
            ),
            upstream_cost=float(
                response.get(
                    "upstream_cost",
                    0.0,
                )
            ),
        )


class Gateway:
    def __init__(
        self,
        *,
        router: Router,
        adapters: dict[str, ProviderAdapter],
        quotas: dict[tuple[str, str], QuotaState] | None = None,
        markup_rate: float = 0.10,
        pricing_version: str = "v1",
    ) -> None:
        if markup_rate < 0:
            raise GatewayError(
                "markup_rate cannot be negative"
            )

        self.router = router
        self.adapters = dict(adapters)
        self.quotas = dict(
            quotas or {}
        )
        self.markup_rate = markup_rate
        self.pricing_version = (
            pricing_version
        )

    def _base_request(
        self,
        request: GatewayRequest,
    ) -> Request:
        return Request(
            task=request.task,
            input_tokens=request.input_tokens,
            max_cost_per_1k_tokens=(
                request.max_cost_per_1k_tokens
            ),
            max_latency_ms=(
                request.max_latency_ms
            ),
            require_local=(
                request.require_local
            ),
            min_quality=(
                request.min_quality
            ),
        )

    def _quota(
        self,
        model: ModelProfile,
    ) -> QuotaState:
        return self.quotas.get(
            (
                model.provider,
                model.name,
            ),
            QuotaState(
                provider=model.provider,
                model=model.name,
            ),
        )

    def _rank(
        self,
        request: GatewayRequest,
    ) -> list[ModelProfile]:
        candidates = self.router.candidates(
            self._base_request(request)
        )

        candidates = [
            model
            for model in candidates
            if self._quota(model).healthy
        ]

        if not candidates:
            raise GatewayError(
                "no healthy model satisfies request constraints"
            )

        def key(
            model: ModelProfile,
        ):
            quota = self._quota(
                model
            )

            free = (
                quota.free_tokens_remaining
                >= request.input_tokens
            )

            if request.policy == "quality_first":
                return (
                    -model.quality,
                    model.cost_per_1k_tokens,
                    model.latency_ms,
                    model.name,
                )

            if request.policy == "lowest_cost":
                return (
                    model.cost_per_1k_tokens,
                    -model.quality,
                    model.latency_ms,
                    model.name,
                )

            if request.policy == "free_first":
                return (
                    0 if free else 1,
                    model.cost_per_1k_tokens,
                    -model.quality,
                    model.latency_ms,
                    model.name,
                )

            if request.policy == "local_first":
                return (
                    0 if model.local else 1,
                    model.cost_per_1k_tokens,
                    -model.quality,
                    model.latency_ms,
                    model.name,
                )

            score = (
                model.quality
                - 0.10
                * (
                    model.latency_ms
                    / 1000.0
                )
                - 0.10
                * model.cost_per_1k_tokens
            )

            return (
                -score,
                model.name,
            )

        return sorted(
            candidates,
            key=key,
        )

    def execute(
        self,
        request: GatewayRequest,
    ) -> dict[str, Any]:
        request_id = str(
            uuid.uuid4()
        )

        ranked = self._rank(
            request
        )

        attempts: list[dict[str, Any]] = []

        last_error = None

        for model in ranked:
            adapter = self.adapters.get(
                model.provider
            )

            if adapter is None:
                attempts.append(
                    {
                        "provider": model.provider,
                        "model": model.name,
                        "status": "unavailable",
                    }
                )
                continue

            try:
                result = adapter.execute(
                    model=model,
                    prompt=request.prompt,
                    request_id=request_id,
                )
            except Exception as exc:
                last_error = exc

                attempts.append(
                    {
                        "provider": model.provider,
                        "model": model.name,
                        "status": "error",
                        "reason": (
                            "provider_execution_failed"
                        ),
                    }
                )

                continue

            quota = self._quota(
                model
            )

            free_tokens_consumed = min(
                quota.free_tokens_remaining,
                (
                    result.usage.input_tokens
                    + result.usage.output_tokens
                ),
            )

            billable_cost = max(
                0.0,
                result.upstream_cost,
            )

            customer_charge = (
                billable_cost
                * (
                    1.0
                    + self.markup_rate
                )
            )

            receipt = {
                "schema": 1,
                "request_id": request_id,
                "shmry_account_id": (
                    request.shmry_account_id
                ),
                "policy": request.policy,
                "selected": {
                    "provider": result.provider,
                    "model": result.model,
                },
                "fallback_attempts": attempts,
                "usage": asdict(
                    result.usage
                ),
                "upstream_cost": round(
                    billable_cost,
                    12,
                ),
                "free_tokens_consumed": (
                    free_tokens_consumed
                ),
                "markup_rate": (
                    self.markup_rate
                ),
                "customer_charge": round(
                    customer_charge,
                    12,
                ),
                "latency_ms": (
                    result.latency_ms
                ),
                "status": result.status,
                "pricing_version": (
                    self.pricing_version
                ),
            }

            canonical = json.dumps(
                receipt,
                sort_keys=True,
                separators=(",", ":"),
            )

            receipt["sha256"] = sha256(
                canonical.encode()
            ).hexdigest()

            return {
                "text": result.text,
                "receipt": receipt,
            }

        raise GatewayError(
            "all provider attempts failed"
        ) from last_error


__all__ = [
    "Gateway",
    "GatewayError",
    "GatewayRequest",
    "GeminiAdapter",
    "LocalAdapter",
    "ProviderAdapter",
    "ProviderResult",
    "ProviderUsage",
    "QuotaState",
]
