"""Transport tests use only an ephemeral loopback HTTP server."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from local_http import open_local_json


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        self.server.seen.append(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if body == b"redirect":
            self.send_response(302)
            self.send_header("Location", "/redirect-target")
            self.end_headers()
        elif body == b"large":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * 1_048_577)
        else:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": "{}"}}).encode())

    def do_GET(self):
        self.server.seen.append(self.path)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")


class LocalTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.seen = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/api/chat"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, data=b"{}"):
        return Request(self.url, data, {"Content-Type": "application/json"})

    def setUp(self):
        self.server.seen.clear()

    def test_ignores_proxy_environment(self):
        bad_proxy = "http://127.0.0.1:1"
        with patch.dict(os.environ, {"http_proxy": bad_proxy, "HTTP_PROXY": bad_proxy,
                                     "ALL_PROXY": bad_proxy, "no_proxy": "", "NO_PROXY": ""}):
            self.assertEqual(open_local_json(self.request())["message"]["content"], "{}")
        self.assertEqual(self.server.seen, ["/api/chat"])

    def test_never_follows_redirect(self):
        with self.assertRaises(HTTPError):
            open_local_json(self.request(b"redirect"))
        self.assertEqual(self.server.seen, ["/api/chat"])

    def test_rejects_remote_and_malformed_endpoints_before_network(self):
        for url in ("http://example.com/api/chat", "http://localhost/api/chat",
                    "https://127.0.0.1/api/chat", self.url + "?extra=1",
                    self.url.replace("/api/chat", "/other")):
            with self.subTest(url=url), self.assertRaises(ValueError):
                open_local_json(Request(url, b"{}"))

    def test_rejects_oversized_response(self):
        with self.assertRaisesRegex(ValueError, "size limit"):
            open_local_json(self.request(b"large"))


if __name__ == "__main__":
    unittest.main()
