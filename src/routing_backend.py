"""Resolve the immutable routing implementation once per gateway startup."""

import os

from .routing import select


def resolve_backend():
    backend = os.environ.get("ROUTING_BACKEND", "python")
    if backend == "python":
        return backend, select
    if backend == "rust":
        try:
            from inference_routing import select as rust_select
        except ImportError as error:
            raise RuntimeError("ROUTING_BACKEND=rust requires the inference-routing extension") from error
        return backend, rust_select
    raise ValueError("ROUTING_BACKEND must be python or rust")
