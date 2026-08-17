import os
import unittest

from aivra import (
    ModelProfile,
    build_router,
)

from aivra_gateway import (
    Gateway,
    GatewayError,
    GatewayRequest,
    GeminiAdapter,
    LocalAdapter,
    QuotaState,
)


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.local = ModelProfile(
            name="qwen-local",
            provider="local",
            tasks=frozenset(
                {"chat", "code"}
            ),
            context_tokens=8192,
            latency_ms=100,
            cost_per_1k_tokens=0.0,
            quality=0.80,
            local=True,
        )

        self.gemini = ModelProfile(
            name="gemini-test",
            provider="gemini",
            tasks=frozenset(
                {"chat", "code"}
            ),
            context_tokens=32768,
            latency_ms=300,
            cost_per_1k_tokens=0.01,
            quality=0.95,
            local=False,
        )

        self.router = build_router(
            [
                self.local,
                self.gemini,
            ]
        )

    @staticmethod
    def local_transport(
        **kwargs,
    ):
        return {
            "text": "local answer",
            "input_tokens": 100,
            "output_tokens": 50,
            "upstream_cost": 0.0,
            "latency_ms": 50,
        }

    @staticmethod
    def gemini_transport(
        **kwargs,
    ):
        self_key = kwargs.get(
            "api_key"
        )

        if not self_key:
            raise RuntimeError(
                "missing key"
            )

        return {
            "text": "gemini answer",
            "input_tokens": 100,
            "output_tokens": 50,
            "upstream_cost": 1.0,
            "latency_ms": 100,
        }

    def test_markup_is_10_percent(self):
        os.environ[
            "GEMINI_API_KEY"
        ] = "secret-test-key"

        gateway = Gateway(
            router=self.router,
            adapters={
                "gemini": GeminiAdapter(
                    transport=(
                        self.gemini_transport
                    )
                ),
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
            markup_rate=0.10,
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-1",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="quality_first",
            )
        )

        self.assertEqual(
            result["receipt"][
                "selected"
            ]["provider"],
            "gemini",
        )

        self.assertEqual(
            result["receipt"][
                "upstream_cost"
            ],
            1.0,
        )

        self.assertEqual(
            result["receipt"][
                "customer_charge"
            ],
            1.1,
        )

        self.assertEqual(
            result["receipt"][
                "markup_rate"
            ],
            0.10,
        )

    def test_free_first_prefers_free_quota(self):
        os.environ[
            "GEMINI_API_KEY"
        ] = "secret-test-key"

        gateway = Gateway(
            router=self.router,
            adapters={
                "gemini": GeminiAdapter(
                    transport=(
                        self.gemini_transport
                    )
                ),
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
            quotas={
                (
                    "gemini",
                    "gemini-test",
                ): QuotaState(
                    provider="gemini",
                    model="gemini-test",
                    free_tokens_remaining=5000,
                ),
            },
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-2",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="free_first",
            )
        )

        self.assertEqual(
            result["receipt"][
                "selected"
            ]["provider"],
            "gemini",
        )

        self.assertGreater(
            result["receipt"][
                "free_tokens_consumed"
            ],
            0,
        )

    def test_local_first_prefers_local(self):
        os.environ[
            "GEMINI_API_KEY"
        ] = "secret-test-key"

        gateway = Gateway(
            router=self.router,
            adapters={
                "gemini": GeminiAdapter(
                    transport=(
                        self.gemini_transport
                    )
                ),
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-3",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="local_first",
            )
        )

        self.assertEqual(
            result["receipt"][
                "selected"
            ]["provider"],
            "local",
        )

    def test_provider_failure_falls_back(self):
        os.environ[
            "GEMINI_API_KEY"
        ] = "secret-test-key"

        def failing_gemini(
            **kwargs,
        ):
            raise RuntimeError(
                "upstream exploded"
            )

        gateway = Gateway(
            router=self.router,
            adapters={
                "gemini": GeminiAdapter(
                    transport=failing_gemini
                ),
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-4",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="quality_first",
            )
        )

        self.assertEqual(
            result["receipt"][
                "selected"
            ]["provider"],
            "local",
        )

        self.assertEqual(
            result["receipt"][
                "fallback_attempts"
            ][0]["status"],
            "error",
        )

    def test_secret_never_in_receipt(self):
        secret = (
            "this-must-never-leak"
        )

        os.environ[
            "GEMINI_API_KEY"
        ] = secret

        gateway = Gateway(
            router=self.router,
            adapters={
                "gemini": GeminiAdapter(
                    transport=(
                        self.gemini_transport
                    )
                ),
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-5",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="quality_first",
            )
        )

        self.assertNotIn(
            secret,
            str(result),
        )

    def test_missing_secret_is_redacted(self):
        os.environ.pop(
            "GEMINI_API_KEY",
            None,
        )

        gateway = Gateway(
            router=build_router(
                [self.gemini]
            ),
            adapters={
                "gemini": GeminiAdapter(
                    transport=(
                        self.gemini_transport
                    )
                ),
            },
        )

        with self.assertRaises(
            GatewayError
        ) as ctx:
            gateway.execute(
                GatewayRequest(
                    shmry_account_id="acct-6",
                    task="chat",
                    prompt="hello",
                    input_tokens=100,
                )
            )

        self.assertNotIn(
            "GEMINI_API_KEY",
            str(ctx.exception),
        )

    def test_receipt_hash_is_present(self):
        gateway = Gateway(
            router=build_router(
                [self.local]
            ),
            adapters={
                "local": LocalAdapter(
                    transport=(
                        self.local_transport
                    )
                ),
            },
        )

        result = gateway.execute(
            GatewayRequest(
                shmry_account_id="acct-7",
                task="chat",
                prompt="hello",
                input_tokens=100,
                policy="local_first",
            )
        )

        self.assertEqual(
            len(
                result["receipt"][
                    "sha256"
                ]
            ),
            64,
        )


if __name__ == "__main__":
    unittest.main()
