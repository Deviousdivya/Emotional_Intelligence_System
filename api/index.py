"""Vercel serverless function for the Emotional Intelligence System.

vercel.json routes both API paths here:
  GET  /api/overview  -> training-set summary
  GET  /api/health    -> liveness check
  GET  /api/catalog   -> plain-language descriptions of every state, step and timing
  POST /api/analyze   -> emotional state, intensity and a suggested next step
  POST /api/explain   -> the words that supported the predicted state
  POST /api/batch     -> up to 25 check-ins at once ({"entries": [...]})
  POST /api/trends    -> summary of a run of check-ins, oldest first ({"entries": [...]})

The model is trained from train_data.csv when the function starts (about 0.2 s), then reused for every request
while the function stays warm. The standard library is the only dependency. Journal text is never logged or stored.
"""

from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catalog import ACTIONS, STATES, TIMINGS  # noqa: E402
from emotion_model import EmotionModel  # noqa: E402
from http_utils import CORS_PREFLIGHT, cors_headers, positive_float_env, request_id  # noqa: E402

MODEL = EmotionModel(
    ROOT / "train_data.csv",
    state_temperature=positive_float_env(os.environ, "STATE_TEMPERATURE"),
    intensity_temperature=positive_float_env(os.environ, "INTENSITY_TEMPERATURE"),
)
MAX_BODY = 128_000
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "")  # comma-separated; empty = no cross-origin access


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Request-Id", request_id(self.headers.get("X-Request-Id")))
        for name, value in cors_headers(self.headers.get("Origin"), ALLOWED_ORIGINS).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        allowed = cors_headers(self.headers.get("Origin"), ALLOWED_ORIGINS)
        self.send_response(204 if allowed else 403)
        for name, value in {**allowed, **(CORS_PREFLIGHT if allowed else {})}.items():
            self.send_header(name, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?", 1)[0].rstrip("/").endswith("/catalog"):
            self._send_json(200, {"states": STATES, "actions": ACTIONS, "timings": TIMINGS})
            return
        if self.path.split("?", 1)[0].rstrip("/").endswith("/health"):
            self._send_json(200, {"status": "ok", "training_samples": MODEL.state_model.total_rows})
            return
        self._send_json(
            200,
            {
                "training_samples": MODEL.state_model.total_rows,
                "state_counts": MODEL.state_counts,
                "states": MODEL.state_model.classes,
                "features": ["journal text", "sleep", "energy", "stress", "session context"],
            },
        )

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY:
                raise ValueError("The check-in could not be read. Please try again.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("The check-in details are incomplete.")
            route = self.path.split("?", 1)[0].rstrip("/")
            if route.endswith("/explain"):
                self._send_json(200, MODEL.explain(payload))
            elif route.endswith("/trends"):
                self._send_json(200, MODEL.trends(payload.get("entries")))
            elif route.endswith("/batch"):
                self._send_json(200, {"results": MODEL.analyze_many(payload.get("entries"))})
            else:
                self._send_json(200, MODEL.analyze(payload))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "The check-in could not be read. Please try again."})
        except ValueError as error:
            self._send_json(400, {"error": str(error)})

    def log_message(self, format_string, *args):
        # Never log request bodies or journal text.
        pass
