import unittest

from aivra import AivraError, ModelProfile, Request, build_router


class AivraTests(unittest.TestCase):
    def setUp(self):
        self.local = ModelProfile(
            name="local-small",
            provider="local",
            tasks=frozenset({"code", "chat"}),
            context_tokens=8192,
            latency_ms=120,
            cost_per_1k_tokens=0.0,
            quality=0.72,
            local=True,
        )
        self.remote = ModelProfile(
            name="remote-large",
            provider="cloud",
            tasks=frozenset({"code", "chat", "reason"}),
            context_tokens=32768,
            latency_ms=400,
            cost_per_1k_tokens=0.02,
            quality=0.94,
            local=False,
        )
        self.router = build_router([self.remote, self.local])

    def test_duplicate_model_rejected(self):
        with self.assertRaises(AivraError):
            self.router.register(self.local)

    def test_context_limit_filters_model(self):
        req = Request(task="code", input_tokens=16000)
        self.assertEqual([m.name for m in self.router.candidates(req)], ["remote-large"])

    def test_local_only(self):
        req = Request(task="chat", input_tokens=1000, require_local=True)
        self.assertEqual(self.router.choose(req).name, "local-small")

    def test_quality_constraint(self):
        req = Request(task="code", input_tokens=1000, min_quality=0.9)
        self.assertEqual(self.router.choose(req).name, "remote-large")

    def test_cost_constraint(self):
        req = Request(task="code", input_tokens=1000, max_cost_per_1k_tokens=0.0)
        self.assertEqual(self.router.choose(req).name, "local-small")

    def test_latency_constraint(self):
        req = Request(task="code", input_tokens=1000, max_latency_ms=200)
        self.assertEqual(self.router.choose(req).name, "local-small")

    def test_no_candidate_raises(self):
        req = Request(task="reason", input_tokens=1000, require_local=True)
        with self.assertRaises(AivraError):
            self.router.choose(req)

    def test_fallback_chain_is_deterministic(self):
        req = Request(task="code", input_tokens=1000)
        self.assertEqual(self.router.fallback_chain(req), self.router.fallback_chain(req))

    def test_receipt_is_reproducible(self):
        req = Request(task="code", input_tokens=1000)
        chosen = self.router.choose(req)
        self.assertEqual(self.router.receipt(req, chosen), self.router.receipt(req, chosen))

    def test_manifest_is_reproducible(self):
        self.assertEqual(self.router.manifest(), self.router.manifest())


if __name__ == "__main__":
    unittest.main()
