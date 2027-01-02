"""Bounded HTTP transport for the local Ollama reviewer."""
import json
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Ignore environment proxies and never forward a request to a redirect target.
_OPENER = build_opener(ProxyHandler({}), NoRedirect())
_MAX_BYTES = 1_048_576


def open_local_json(request, timeout=90):
    parsed = urlsplit(request.full_url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1")
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != "/api/chat"):
        raise ValueError("Expected a loopback HTTP Ollama chat endpoint")
    with _OPENER.open(request, timeout=timeout) as response:
        body = response.read(_MAX_BYTES + 1)
    if len(body) > _MAX_BYTES:
        raise ValueError("Local model response exceeds size limit")
    return json.loads(body)
