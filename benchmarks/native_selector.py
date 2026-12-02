"""Measure installed selector calls including Candidate-to-tuple conversion.

Run from the repository root with the release wheel installed. Output contains
raw nanosecond samples and environment provenance, never a gateway speedup.
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

from inference_routing import select as native_select
from src.routing import Candidate, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
                "src/routing.py", "rust-control-plane/src/routing.rs",
                "rust-python-selector/src/lib.rs", "rust-python-selector/Cargo.toml",
                "rust-python-selector/Cargo.lock",
                "rust-python-selector/python/inference_routing/__init__.py",
                "benchmarks/native_selector.py",
            )
        },
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "wheel": args.wheel.name,
        "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
        "package_version": importlib.metadata.version("inference-routing"),
        "build": "maturin --release --locked",
        "timer": "perf_counter_ns; one synchronous adapter call per sample",
        "warmup_calls": 1000, "repeats": 5, "samples_per_repeat": args.samples,
        "scope": "selector only; includes conversion; no HTTP, admission, workers or GPU",
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = []
    with gzip.open(args.output / "raw.jsonl.gz", "wt") as output:
        for size in (2, 16, 128):
            candidates = tuple(Candidate(f"worker-{i:03}", i % 3, i % 2, 2 ** 80 + i) for i in range(size))
            credits = {candidate.id: -(2 ** 90) for candidate in candidates}
            for policy in ("least-inflight", "least-queue-depth", "round-robin", "weighted-capacity"):
                measurements = {"python": [], "rust": []}
                for repeat in range(5):
                    # Alternate backend order to reduce warm-cache/order bias.
                    backends = [("python", select), ("rust", native_select)]
                    for name, selector in backends[::1 if repeat % 2 == 0 else -1]:
                        for _ in range(1000):
                            selector(candidates, policy, "worker-001", credits)
                        samples = []
                        for _ in range(args.samples):
                            start = perf_counter_ns()
                            selector(candidates, policy, "worker-001", credits)
                            samples.append(perf_counter_ns() - start)
                        measurements[name].extend(samples)
                        output.write(json.dumps({"backend": name, "candidates": size, "policy": policy,
                                                 "repeat": repeat, "samples_ns": samples}) + "\n")
                for name, samples in measurements.items():
                    ordered = sorted(samples)
                    summary.append({"backend": name, "candidates": size, "policy": policy,
                                    **{f"p{percent}_us": ordered[(len(ordered) * percent + 99) // 100 - 1] / 1000
                                       for percent in (50, 95, 99)}})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
