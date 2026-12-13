"""CLI arguments and endpoint options shared by the file-backed task evals."""

import argparse
import json

from halo.entrypoints.generic_env_eval import run_generic_env_eval
from halo.env import env_str
from halo.log import configure_cli_logging
from scripts.environments.inference.eval_env import build_parser


def _openai_base_url(server_url: str) -> str:
    url = server_url.rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    parser.set_defaults(num_examples=0)
    parser.add_argument(
        "--server-url",
        dest="base_url",
        type=_openai_base_url,
        help="vLLM server URL, with or without /v1 (defaults to VLLM_SERVER_URL when neither URL flag is passed).",
    )
    if server_url := env_str("VLLM_SERVER_URL"):
        parser.set_defaults(base_url=_openai_base_url(server_url))
    return parser.parse_args(argv)


def run_task_eval(args: argparse.Namespace, env_type: str, **env_overrides) -> None:
    configure_cli_logging()
    args.env_type = env_type
    args.context_fields = ["id"]
    args.env_kwargs = json.dumps({**json.loads(args.env_kwargs), **env_overrides})
    run_generic_env_eval(args)
