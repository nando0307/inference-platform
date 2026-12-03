"""Build a reproducible synthetic workload using the cached model tokenizer."""

import argparse

from .common import write_json
from src.workload_spec import (
    LONG_PROMPT, MODEL_ID, SHORT_PROMPT, build_workload,
)

__all__ = ["LONG_PROMPT", "MODEL_ID", "SHORT_PROMPT", "build_workload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL_ID, "Qwen/Qwen3-1.7B"), default=MODEL_ID)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = build_workload(args.model)
    write_json(args.output, manifest)
    print(f"Model revision: {manifest['model_revision']}")
    for case in manifest["cases"]:
        print(f"{case['name']}: {case['prompt_tokens']} formatted input tokens, "
              f"{case['max_tokens']} maximum output tokens")


if __name__ == "__main__":
    main()
