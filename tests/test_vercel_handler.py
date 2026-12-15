"""Tests for the Vercel serverless handler (api/index.py), served on an ephemeral local port."""

import json
from http.server import ThreadingHTTPServer
import threading
import unittest
import urllib.error
import urllib.request

from api import index


class VercelHandlerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), index.handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, path, body=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, dict(response.headers), json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                return error.code, dict(error.headers), json.load(error)

    def test_health(self):
        status, _, body = self.call("/api/health")
        self.assertEqual((status, body["status"]), (200, "ok"))

    def test_overview(self):
        status, _, body = self.call("/api/overview")
        self.assertEqual(status, 200)
        self.assertIn("states", body)

    def test_analyze_ok_and_not_cached(self):
        status, headers, body = self.call("/api/analyze", {"journal_text": "a quiet, steady morning"})
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body)
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_analyze_rejects_bad_json(self):
        status, _, body = self.call("/api/analyze", raw=b"{nope")
        self.assertEqual(status, 400)
        self.assertIn("error", body)

    def test_analyze_rejects_empty_text(self):
        self.assertEqual(self.call("/api/analyze", {"journal_text": " "})[0], 400)

    def test_analyze_rejects_non_object(self):
        self.assertEqual(self.call("/api/analyze", [1, 2])[0], 400)

    def test_explain_returns_supporting_words(self):
        status, *rest = self.call("/api/explain", {"journal_text": "I feel completely overwhelmed by work"})
        body = rest[-1]
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body)
        self.assertIsInstance(body["supporting_words"], list)

    def test_batch_isolates_bad_entries(self):
        status, *rest = self.call("/api/batch", {"entries": [{"journal_text": "calm"}, {"journal_text": ""}]})
        body = rest[-1]
        self.assertEqual(status, 200)
        self.assertIn("predicted_state", body["results"][0])
        self.assertIn("error", body["results"][1])

    def test_batch_requires_a_list(self):
        status, *_ = self.call("/api/batch", {"entries": "nope"})
        self.assertEqual(status, 400)

    def test_trends_summarises_entries(self):
        status, *rest = self.call("/api/trends", {"entries": [{"journal_text": "calm"}, {"journal_text": "stressed out"}]})
        self.assertEqual(status, 200)
        self.assertEqual(rest[-1]["check_ins"], 2)

    def test_trends_rejects_a_bad_entry(self):
        status, *_ = self.call("/api/trends", {"entries": [{"journal_text": ""}]})
        self.assertEqual(status, 400)

    def test_request_id_header_and_cors_off_by_default(self):
        req = urllib.request.Request(self.base + "/api/health", headers={"Origin": "https://a.example", "X-Request-Id": "trace-abc-12345"})
        with urllib.request.urlopen(req) as response:
            self.assertEqual(response.headers["X-Request-Id"], "trace-abc-12345")
            self.assertIsNone(response.headers["Access-Control-Allow-Origin"])

    def test_cors_for_an_allowed_origin(self):
        original = index.ALLOWED_ORIGINS
        index.ALLOWED_ORIGINS = "https://a.example"
        try:
            req = urllib.request.Request(self.base + "/api/analyze", headers={"Origin": "https://a.example"}, method="OPTIONS")
            with urllib.request.urlopen(req) as response:
                self.assertEqual(response.status, 204)
                self.assertEqual(response.headers["Access-Control-Allow-Origin"], "https://a.example")
        finally:
            index.ALLOWED_ORIGINS = original

    def test_catalog_describes_every_state(self):
        status, *rest = self.call("/api/catalog")
        self.assertEqual(status, 200)
        self.assertEqual(set(rest[-1]), {"states", "actions", "timings"})
        self.assertIn("calm", rest[-1]["states"])


if __name__ == "__main__":
    unittest.main()
