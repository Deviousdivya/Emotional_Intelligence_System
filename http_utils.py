"""Small helpers shared by the local server and the Vercel function (standard library only)."""

import re
import uuid

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def request_id(incoming=None):
    """Keep a well-formed id sent by a proxy, otherwise make a new one, so a failure can be traced without logging text."""
    return incoming if incoming and _REQUEST_ID.match(incoming) else uuid.uuid4().hex


def cors_headers(origin, allowed):
    """Headers to add for a cross-origin request.

    `allowed` is a comma-separated allow-list (or "*"). Nothing is added when it is empty, which is the default, so
    browsers keep blocking cross-origin calls unless the owner opts in. A matching origin is echoed back with Vary.
    """
    allowed = (allowed or "").strip()
    if not allowed:
        return {}
    if allowed == "*":
        return {"Access-Control-Allow-Origin": "*"}
    if origin and origin in {item.strip() for item in allowed.split(",")}:
        return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
    return {}


CORS_PREFLIGHT = {
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, X-Request-Id",
    "Access-Control-Max-Age": "600",
}


def positive_float_env(environ, name, default=1.0):
    """A positive float from an environment mapping; anything missing, malformed or non-positive gives `default`."""
    try:
        value = float(environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if value > 0 and value != float("inf") else default


def etag_for(body):
    """A strong ETag for a response body (bytes)."""
    import hashlib

    return '"' + hashlib.sha256(body).hexdigest()[:16] + '"'


def not_modified(if_none_match, etag):
    """True when the client already has this version (handles a comma-separated list and the * wildcard)."""
    if not if_none_match:
        return False
    candidates = [c.strip().removeprefix("W/") for c in if_none_match.split(",")]
    return "*" in candidates or etag in candidates
