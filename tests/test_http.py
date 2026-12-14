"""End-to-end tests for the local HTTP server (app.py) on an ephemeral port."""

import json
from http.server import ThreadingHTTPServer
import threading
import unittest
import urllib.error
import urllib.request

import app


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.AppHandler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.load(error)

    def test_health(self):
        status, body = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertGreater(body["training_samples"], 0)

    def test_overview_lists_states(self):
        status, body = self.request("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(sum(body["state_counts"].values()), body["training_samples"])

    def test_analyze_returns_prediction(self):
        status, body = self.request("/api/analyze", {"journal_text": "I feel steady and ready to work"})
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body)

    def test_analyze_rejects_empty_text(self):
        status, body = self.request("/api/analyze", {"journal_text": ""})
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    def test_analyze_rejects_non_object_body(self):
        status, _ = self.request("/api/analyze", ["not", "an", "object"])
        self.assertEqual(status, 400)

    def test_unknown_route_is_404(self):
        status, _ = self.request("/api/nope")
        self.assertEqual(status, 404)

    def test_static_path_traversal_is_blocked(self):
        status, _ = self.request("/static/..%2f..%2fapp.py")
        self.assertEqual(status, 404)

    def test_explain_returns_supporting_words(self):
        status, *rest = self.request("/api/explain", {"journal_text": "I feel completely overwhelmed by work"})
        body = rest[-1]
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body)
        self.assertIsInstance(body["supporting_words"], list)

    def test_batch_isolates_bad_entries(self):
        status, *rest = self.request("/api/batch", {"entries": [{"journal_text": "calm"}, {"journal_text": ""}]})
        body = rest[-1]
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body["results"][0])
        self.assertIn("error", body["results"][1])

    def test_batch_requires_a_list(self):
        status, *_ = self.request("/api/batch", {"entries": "nope"})
        self.assertEqual(status, 400)

    def test_trends_summarises_entries(self):
        status, *rest = self.request("/api/trends", {"entries": [{"journal_text": "calm"}, {"journal_text": "stressed out"}]})
        self.assertEqual(status, 200)
        self.assertEqual(rest[-1]["check_ins"], 2)

    def test_trends_rejects_a_bad_entry(self):
        status, *_ = self.request("/api/trends", {"entries": [{"journal_text": ""}]})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()


class RateLimitTests(unittest.TestCase):
    def test_posts_are_limited_per_client(self):
        from ratelimit import RateLimiter

        original = app.LIMITER
        app.LIMITER = RateLimiter(limit=2, window=60)
        server = ThreadingHTTPServer(("127.0.0.1", 0), app.AppHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            codes = []
            for _ in range(3):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_address[1]}/api/analyze",
                    data=json.dumps({"journal_text": "calm"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req) as response:
                        codes.append(response.status)
                except urllib.error.HTTPError as error:
                    with error:
                        codes.append(error.code)
            self.assertEqual(codes, [200, 200, 429])
        finally:
            server.shutdown()
            server.server_close()
            app.LIMITER = original
