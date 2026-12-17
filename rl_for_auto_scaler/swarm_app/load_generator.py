"""Dynamic HTTP load generator to stress-test the Docker Swarm service."""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import time

import numpy as np
import requests


def compute_target_rps(elapsed: float, duration: float, min_rps: float, max_rps: float, pattern: str) -> float:
    if pattern == "constant":
        return max_rps
    if pattern == "wave":
        phase = 2.0 * math.pi * (elapsed / max(duration, 1.0)) * 2.0
        return min_rps + (max_rps - min_rps) * 0.5 * (1.0 + math.sin(phase - math.pi / 2.0))
    if pattern == "burst":
        cycle = elapsed % 60.0
        return max_rps if 20.0 <= cycle <= 38.0 else min_rps
    return min_rps


def run_load(url: str, duration: float, min_rps: float, max_rps: float, pattern: str) -> None:
    start_time = time.monotonic()
    print(f"[LoadGen] Target={url} pattern={pattern} rps=[{min_rps}, {max_rps}] duration={duration}s")

    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        while True:
            now = time.monotonic()
            elapsed = now - start_time
            if elapsed >= duration:
                break

            target_rps = max(1, int(round(compute_target_rps(elapsed, duration, min_rps, max_rps, pattern))))
            window_start = time.monotonic()
            latencies: list[float] = []
            errors = 0

            def _hit(_: int) -> float | None:
                t0 = time.perf_counter()
                try:
                    resp = requests.get(url, timeout=3.0)
                    if resp.ok:
                        return (time.perf_counter() - t0) * 1000.0
                except requests.RequestException:
                    return None
                return None

            # Pace request dispatch across the 1s window to avoid artificial SYN micro-bursts
            # while still opening fresh connections so Docker Swarm's L4 routing mesh balances across replicas.
            interval = 1.0 / target_rps
            futures = []
            for idx in range(target_rps):
                futures.append(pool.submit(_hit, idx))
                target_next = window_start + (idx + 1) * interval
                sleep_step = target_next - time.monotonic()
                if sleep_step > 0:
                    time.sleep(sleep_step)

            for fut in futures:
                res = fut.result()
                if res is None:
                    errors += 1
                else:
                    latencies.append(res)

            p95 = float(np.percentile(latencies, 95)) if latencies else 3000.0
            print(
                f"[LoadGen t={elapsed:5.1f}s] target_rps={target_rps:3d} ok={len(latencies):3d} "
                f"err={errors:2d} p95={p95:6.1f}ms"
            )

            sleep_rem = 1.0 - (time.monotonic() - window_start)
            if sleep_rem > 0:
                time.sleep(sleep_rem)


def main() -> None:
    parser = argparse.ArgumentParser(description="HTTP load generator for Docker Swarm service")
    parser.add_argument("--url", default="http://localhost:8080/work")
    parser.add_argument("--duration", type=float, default=300.0)
    parser.add_argument("--min-rps", type=float, default=10.0)
    parser.add_argument("--max-rps", type=float, default=80.0)
    parser.add_argument("--pattern", choices=["wave", "burst", "constant"], default="wave")
    args = parser.parse_args()
    run_load(args.url, args.duration, args.min_rps, args.max_rps, args.pattern)


if __name__ == "__main__":
    main()
