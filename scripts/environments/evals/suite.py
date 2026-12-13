"""Run pinned endpoint evaluations, one benchmark at a time."""

import argparse
import importlib
import json
import os
import sys
import traceback
from pathlib import Path

from .runtime import Run
from .tb_science import DOMAINS as TB_SCIENCE_DOMAINS

BENCHMARKS = {
    "bfcl-v3": "bfcl",
    "terminal-bench-science": "tb_science",
    "science-agent-bench": "science",
    "bixbench-mcq": "mcq",
    "labbench-protocolqa": "mcq",
    "labbench-tableqa": "mcq",
    "swebench-verified": "swe",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="append", choices=tuple(BENCHMARKS), help="Repeat to select benchmarks.")
    parser.add_argument("--endpoint", required=True, help="OpenAI-compatible API base URL, typically ending in /v1.")
    parser.add_argument("--model", required=True, help="Model ID returned by the endpoint's /models.")
    parser.add_argument("--run-name", required=True, help="New run name. Existing output is never overwritten.")
    parser.add_argument("--limit", type=int, help="Take this many items per benchmark, in pinned order.")
    parser.add_argument("--max-workers", type=int, default=16, help="Maximum concurrent episodes per benchmark.")
    parser.add_argument("--max-turns", type=int, default=24, help="Maximum assistant turns per agent episode.")
    parser.add_argument("--timeout", type=float, default=600, help="Per-request HTTP timeout in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Seed the evaluation's choice order, not the server.")
    parser.add_argument("--sampling", type=json.loads, help="JSON object overriding the Qwen3.6 thinking defaults.")
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Results root; each run writes OUTPUT_ROOT/<benchmark>/<run-name>.",
    )
    parser.add_argument("--cache", type=Path, help="Shared data and harness directory. Defaults to OUTPUT_ROOT/cache.")
    parser.add_argument(
        "--tb-science-domain", choices=TB_SCIENCE_DOMAINS, help="Run only this Terminal-Bench-Science discipline."
    )
    parser.add_argument("--science-archive", type=Path)
    parser.add_argument("--science-sha256")
    parser.add_argument("--science-image")
    parser.add_argument("--table-input", choices=("ocr", "vision"), default="ocr")
    args = parser.parse_args()
    if args.cache is None:
        args.cache = args.output_root / "cache"
    args.cache = args.cache.resolve()
    args.output_root = args.output_root.resolve()
    if args.limit is not None and args.limit < 1 or args.max_turns < 1 or args.timeout <= 0:
        parser.error("limit, max turns and timeout must be positive")
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")
    if args.sampling is not None and not isinstance(args.sampling, dict):
        parser.error("sampling must be a JSON object")
    selected = set(args.bench or BENCHMARKS)
    rows = []
    failed = False
    for bench, adapter in BENCHMARKS.items():
        if bench not in selected:
            continue
        try:
            if adapter == "bfcl":
                os.environ.setdefault("BFCL_PROJECT_ROOT", str(args.cache / "bfcl"))
            module = importlib.import_module(f".{adapter}", __package__)
            version = module.VERSIONS[bench] if hasattr(module, "VERSIONS") else module.BENCHMARK_VERSION
            run = Run(args, bench, version)
        except (ImportError, OSError, ValueError) as error:
            print(f"{bench}: {error}", file=sys.stderr)
            rows.append((bench, "-", "-", "not started"))
            failed = True
            continue
        error_message = None
        try:
            module.run(run)
            if not run.ids:
                raise RuntimeError("no episodes were scored")
        except Exception as error:
            error_message = str(error) or type(error).__name__
            traceback.print_exc()
            failed = True
        except KeyboardInterrupt:
            run.finish("interrupted")
            raise
        result = run.finish(error_message)
        score = f"{result['passed']}/{result['episodes']}" if result["episodes"] else "-"
        rows.append((bench, score, f"{result['wall_seconds']:.1f}", result["status"]))
    print(f"{'Benchmark':<24} {'Passed':>12} {'Seconds':>12}   Status")
    for bench, score, seconds, status in rows:
        print(f"{bench:<24} {score:>12} {seconds:>12}   {status}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
