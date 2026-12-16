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

    def test_catalog_describes_every_state(self):
        status, *rest = self.request("/api/catalog")
        self.assertEqual(status, 200)
        self.assertEqual(set(rest[-1]), {"states", "actions", "timings"})
        self.assertIn("calm", rest[-1]["states"])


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


class HeaderTests(ServerTests):
    """Reuses the server from ServerTests (and so also re-runs its tests; they are cheap)."""

    def raw(self, path, headers=None, method="GET"):
        req = urllib.request.Request(self.base + path, headers=headers or {}, method=method)
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, response.headers
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.headers

    def test_every_response_has_a_request_id(self):
        _, headers = self.raw("/api/health")
        self.assertRegex(headers["X-Request-Id"], r"^[0-9a-f]{32}$")

    def test_a_good_incoming_request_id_is_kept(self):
        _, headers = self.raw("/api/health", {"X-Request-Id": "trace-abc-12345"})
        self.assertEqual(headers["X-Request-Id"], "trace-abc-12345")

    def test_no_cors_headers_by_default(self):
        _, headers = self.raw("/api/health", {"Origin": "https://a.example"})
        self.assertIsNone(headers["Access-Control-Allow-Origin"])

    def test_preflight_is_refused_when_cors_is_off(self):
        status, _ = self.raw("/api/analyze", {"Origin": "https://a.example"}, method="OPTIONS")
        self.assertEqual(status, 403)

    def test_allowed_origin_gets_cors_headers_and_a_preflight(self):
        original = app.ALLOWED_ORIGINS
        app.ALLOWED_ORIGINS = "https://a.example"
        try:
            _, headers = self.raw("/api/health", {"Origin": "https://a.example"})
            self.assertEqual(headers["Access-Control-Allow-Origin"], "https://a.example")
            status, headers = self.raw("/api/analyze", {"Origin": "https://a.example"}, method="OPTIONS")
            self.assertEqual(status, 204)
            self.assertIn("POST", headers["Access-Control-Allow-Methods"])
            _, headers = self.raw("/api/health", {"Origin": "https://evil.example"})
            self.assertIsNone(headers["Access-Control-Allow-Origin"])
        finally:
            app.ALLOWED_ORIGINS = original

    def test_overview_and_catalog_support_etag_revalidation(self):
        for path in ("/api/overview", "/api/catalog"):
            status, headers = self.raw(path)
            self.assertEqual(status, 200)
            tag = headers["ETag"]
            self.assertRegex(tag, r'^"[0-9a-f]{16}"$')
            status, headers = self.raw(path, {"If-None-Match": tag})
            self.assertEqual(status, 304, path)
            self.assertEqual(headers["ETag"], tag)
            status, _ = self.raw(path, {"If-None-Match": '"stale"'})
            self.assertEqual(status, 200)
