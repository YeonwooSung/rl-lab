"""Sample CPU-bound HTTP microservice to deploy on Docker Swarm."""

from __future__ import annotations

import math
import os
import socket
import threading
import time
from collections import deque

from flask import Flask, jsonify, request

app = Flask(__name__)

_WINDOW_SEC = 10.0
_req_timestamps: deque[float] = deque()
_lock = threading.Lock()
_DEFAULT_ITERS = int(os.environ.get("WORK_ITERATIONS", "30000"))


def _record_request_and_get_rps() -> float:
    now = time.monotonic()
    with _lock:
        _req_timestamps.append(now)
        cutoff = now - _WINDOW_SEC
        while _req_timestamps and _req_timestamps[0] < cutoff:
            _req_timestamps.popleft()
        return len(_req_timestamps) / _WINDOW_SEC


@app.get("/health")
def health():
    return jsonify({"status": "ok", "container": socket.gethostname()}), 200


@app.get("/work")
def work():
    t0 = time.perf_counter()
    iters = int(request.args.get("iters", _DEFAULT_ITERS))
    iters = max(1000, min(iters, 300_000))

    # Deterministic CPU work so latency increases under high concurrency per replica
    acc = 0.0
    for i in range(1, iters):
        acc += math.sqrt(i) * 0.0001

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rps = _record_request_and_get_rps()
    return jsonify(
        {
            "container": socket.gethostname(),
            "elapsed_ms": round(elapsed_ms, 2),
            "rps": round(rps, 2),
            "checksum": round(acc, 4),
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8080")), threaded=True)
