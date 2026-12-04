"""Spawned HTTP integration tests without touching the policy server or robot."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import json_numpy
import numpy as np
import pytest

from inspect_robots_yam.process_transport import ProcessTransport


class Handler(BaseHTTPRequestHandler):
    """Echo wire data for checking ownership, reset flags and image fidelity."""

    def do_POST(self):
        data = json_numpy.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/fail":
            self.send_error(503)
            return
        result = {
            "reset": data["reset"],
            "pixel": int(data["top_cam"][0, 0, 0]),
            "shape": data["top_cam"].shape,
            "instruction": data["instruction"],
        }
        body = json.dumps(result).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_process_http_reset_and_buffer_reuse():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = ProcessTransport()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        for pixel, reset in [(1, True), (2, False), (3, True)]:
            result = transport(
                url,
                {
                    "top_cam": np.full((4, 5, 3), pixel, np.uint8),
                    "reset": reset,
                    "instruction": "same prompt",
                },
                2,
            )
            assert result == {
                "pixel": pixel,
                "reset": reset,
                "shape": [4, 5, 3],
                "instruction": "same prompt",
            }
        assert transport.pool.submit(os.getpid).result() != os.getpid()
        with pytest.raises(Exception, match="503"):
            transport(
                url + "/fail",
                {
                    "top_cam": np.zeros((4, 5, 3), np.uint8),
                    "reset": False,
                    "instruction": "same prompt",
                },
                2,
            )
        # Error response does not poison future explicit reset requests.
        assert transport(
            url,
            {"top_cam": np.ones((8, 8, 3), np.uint8), "reset": True, "instruction": "same prompt"},
            2,
        )["reset"]
    finally:
        transport.close()
        server.shutdown()
        server.server_close()
        thread.join()
    assert transport.shm is None and transport.pool is None
