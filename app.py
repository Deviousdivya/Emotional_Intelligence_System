"""Local web interface for the Emotional Intelligence System."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import urllib.parse

from catalog import ACTIONS, STATES, TIMINGS
from emotion_model import EmotionModel
from http_utils import CORS_PREFLIGHT, cors_headers, etag_for, not_modified, positive_float_env, request_id
from ratelimit import RateLimiter


BASE_DIR = Path(__file__).resolve().parent
# the same files are served by this local server and by Vercel (which serves /public as static files)
PUBLIC_DIR = BASE_DIR / "public"
STATIC_DIR = PUBLIC_DIR / "static"
TEMPLATE_DIR = PUBLIC_DIR
# STATE_TEMPERATURE / INTENSITY_TEMPERATURE soften over-confident probabilities (see evaluate.py --temperature); default 1 = unchanged
MODEL = EmotionModel(
    BASE_DIR / "train_data.csv",
    state_temperature=positive_float_env(os.environ, "STATE_TEMPERATURE"),
    intensity_temperature=positive_float_env(os.environ, "INTENSITY_TEMPERATURE"),
)
# POST requests per client per minute; set RATE_LIMIT=0 to turn limiting off
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "")  # comma-separated; empty = no cross-origin access
LIMITER = RateLimiter(limit=int(os.environ.get("RATE_LIMIT", "60")))


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


class AppHandler(BaseHTTPRequestHandler):
    server_version = "StillLocal/1.0"

    def _send(self, status, content, content_type):
        self.send_response(status)
        self.send_header("X-Request-Id", request_id(self.headers.get("X-Request-Id")))
        for name, value in cors_headers(self.headers.get("Origin"), ALLOWED_ORIGINS).items():
            self.send_header(name, value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, status, value):
        self._send(status, json_bytes(value), "application/json; charset=utf-8")

    def _send_cacheable_json(self, value):
        """For data that only changes with a deploy: an ETag lets a client revalidate with a tiny 304."""
        body = json_bytes(value)
        tag = etag_for(body)
        if not_modified(self.headers.get("If-None-Match"), tag):
            self.send_response(304)
            self.send_header("ETag", tag)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", tag)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Request-Id", request_id(self.headers.get("X-Request-Id")))
        for name, value in cors_headers(self.headers.get("Origin"), ALLOWED_ORIGINS).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        # CORS preflight: answer only for allowed origins; otherwise there is nothing to grant
        allowed = cors_headers(self.headers.get("Origin"), ALLOWED_ORIGINS)
        self.send_response(204 if allowed else 403)
        for name, value in {**allowed, **(CORS_PREFLIGHT if allowed else {})}.items():
            self.send_header(name, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        route = urllib.parse.urlsplit(self.path).path
        if route == "/api/health":
            self._send_json(200, {"status": "ok", "training_samples": MODEL.state_model.total_rows})
            return

        if route == "/api/catalog":
            self._send_cacheable_json({"states": STATES, "actions": ACTIONS, "timings": TIMINGS})
            return

        if route == "/api/overview":
            self._send_cacheable_json(
                {
                    "training_samples": MODEL.state_model.total_rows,
                    "state_counts": MODEL.state_counts,
                    "states": MODEL.state_model.classes,
                    "features": ["journal text", "sleep", "energy", "stress", "session context"],
                },
            )
            return

        if route == "/":
            page = (TEMPLATE_DIR / "index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
            return

        if route.startswith("/static/"):
            relative = route.removeprefix("/static/")
            candidate = (STATIC_DIR / relative).resolve()
            try:
                candidate.relative_to(STATIC_DIR.resolve())
            except ValueError:
                self._send_json(404, {"error": "Not found"})
                return
            if candidate.is_file():
                content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
                if content_type.startswith("text/") or content_type in ("application/javascript",):
                    content_type += "; charset=utf-8"
                self._send(200, candidate.read_bytes(), content_type)
                return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        route = urllib.parse.urlsplit(self.path).path
        if route not in ("/api/analyze", "/api/explain", "/api/batch", "/api/trends"):
            self._send_json(404, {"error": "Not found"})
            return
        if not LIMITER.allow(self.client_address[0]):
            self._send_json(429, {"error": "Too many check-ins. Please wait a minute and try again."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 128_000:
                raise ValueError("The check-in could not be read. Please try again.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("The check-in details are incomplete.")
            if route == "/api/explain":
                result = MODEL.explain(payload)
            elif route == "/api/trends":
                result = MODEL.trends(payload.get("entries"))
            elif route == "/api/batch":
                result = {"results": MODEL.analyze_many(payload.get("entries"))}
            else:
                result = MODEL.analyze(payload)
            self._send_json(200, result)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "The check-in could not be read. Please try again."})
        except ValueError as error:
            self._send_json(400, {"error": str(error)})

    def log_message(self, format_string, *args):
        # Do not log request bodies or journal text.
        super().log_message(format_string, *args)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    port = int(os.environ.get("PORT", "8001"))
    print(f"Emotional Intelligence System running at http://{host}:{port}")
    print(f"Trained from {MODEL.state_model.total_rows:,} local reflections. Journal text is not saved by the server.")
    try:
        ThreadingHTTPServer((host, port), AppHandler).serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
