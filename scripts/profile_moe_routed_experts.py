#!/usr/bin/env python3
"""Latency-style MoE run that also persists vLLM routed expert outputs.

This is intentionally local to SMoE-advanced-profiling so the older
mixtral_inference run scripts remain untouched. It mirrors vLLM's benchmark
latency driver, but keeps the RequestOutput objects long enough to write the
per-request routed_experts arrays returned by vLLM.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from vllm.benchmarks.lib.utils import (
    convert_to_pytorch_benchmark_format,
    write_to_json,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.inputs import PromptType
from vllm.sampling_params import BeamSearchParams


def expert_to_rank(
    expert_id: int,
    *,
    num_experts: int,
    num_ranks: int,
    placement: str,
) -> int:
    if placement == "linear":
        experts_per_rank = (num_experts + num_ranks - 1) // num_ranks
        return min(expert_id // experts_per_rank, num_ranks - 1)
    if placement == "round_robin":
        return expert_id % num_ranks
    raise ValueError(f"Unsupported placement: {placement}")


def save_to_pytorch_benchmark_format(
    args: argparse.Namespace, results: dict[str, Any]
) -> None:
    if not args.output_json:
        return
    pt_records = convert_to_pytorch_benchmark_format(
        args=args,
        metrics={"latency": results["latencies"]},
        extra_info={k: results[k] for k in ["avg_latency", "percentiles"]},
    )
    if pt_records:
        pt_file = f"{os.path.splitext(args.output_json)[0]}.pytorch.json"
        write_to_json(pt_file, pt_records)


def add_cli_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--input-len", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument("--num-iters-warmup", type=int, default=10)
    parser.add_argument("--num-iters", type=int, default=30)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--disable-detokenize", action="store_true")
    parser.add_argument("--prompt-seed", type=int, default=0)
    parser.add_argument("--routed-output-dir", type=Path, required=True)
    parser.add_argument("--routed-prefix", type=str, default="routed_experts")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument(
        "--routed-token-csv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write one gzip CSV row per token/layer/top-k routed assignment.",
    )

    parser = EngineArgs.add_cli_args(parser)
    parser.set_defaults(enable_prefix_caching=False)
    return parser


def rank_env() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def write_csv_header(handle: Any, fieldnames: list[str]) -> csv.DictWriter:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    return writer


def routed_artifact_paths(
    output_dir: Path,
    prefix: str,
    rank: int,
) -> dict[str, Path]:
    return {
        "tokens": output_dir / f"{prefix}_tokens_rank{rank}.csv.gz",
        "flows": output_dir / f"{prefix}_flows_rank{rank}.csv",
        "requests": output_dir / f"{prefix}_requests_rank{rank}.csv",
        "npz": output_dir / f"{prefix}_raw_rank{rank}.npz",
        "summary": output_dir / f"{prefix}_summary_rank{rank}.json",
    }


def persist_routed_outputs(
    *,
    outputs: list[Any],
    iteration: int,
    rank: int,
    world_size: int,
    placement: str,
    hidden_size: int,
    dtype_bytes: int,
    token_writer: csv.DictWriter | None,
    request_writer: csv.DictWriter,
    raw_records: list[dict[str, Any]],
    flow_counts: dict[tuple[int, int, int, int, int, str], int],
) -> tuple[int, int, int]:
    request_rows = 0
    token_rows = 0
    missing_routed = 0

    for request_index, request_output in enumerate(outputs):
        prompt_ids = list(request_output.prompt_token_ids or [])
        prompt_len = len(prompt_ids)
        request_id = str(request_output.request_id)
        for completion in request_output.outputs:
            completion_index = int(completion.index)
            output_ids = list(completion.token_ids or [])
            routed = completion.routed_experts
            if routed is None:
                missing_routed += 1
                request_writer.writerow(
                    {
                        "iteration": iteration,
                        "src_rank": rank,
                        "request_index": request_index,
                        "request_id": request_id,
                        "completion_index": completion_index,
                        "prompt_len": prompt_len,
                        "output_len": len(output_ids),
                        "routed_seq_len": 0,
                        "num_layers": 0,
                        "top_k": 0,
                        "missing_routed_experts": 1,
                    }
                )
                request_rows += 1
                continue

            routed_arr = np.asarray(routed, dtype=np.int32)
            if routed_arr.ndim != 3:
                raise ValueError(
                    "Expected routed_experts shape [seq_len, num_layers, top_k], "
                    f"got {routed_arr.shape}"
                )
            seq_len, num_layers, top_k = routed_arr.shape
            num_experts = int(routed_arr.max()) + 1 if routed_arr.size else 0
            raw_key = f"iter{iteration}_req{request_index}_comp{completion_index}"
            raw_records.append(
                {
                    "key": raw_key,
                    "array": routed_arr,
                    "request_id": request_id,
                    "request_index": request_index,
                    "completion_index": completion_index,
                    "prompt_token_ids": np.asarray(prompt_ids, dtype=np.int32),
                    "output_token_ids": np.asarray(output_ids, dtype=np.int32),
                }
            )
            request_writer.writerow(
                {
                    "iteration": iteration,
                    "src_rank": rank,
                    "request_index": request_index,
                    "request_id": request_id,
                    "completion_index": completion_index,
                    "prompt_len": prompt_len,
                    "output_len": len(output_ids),
                    "routed_seq_len": seq_len,
                    "num_layers": num_layers,
                    "top_k": top_k,
                    "missing_routed_experts": 0,
                }
            )
            request_rows += 1

            for token_position in range(seq_len):
                token_phase = "prompt" if token_position < prompt_len else "decode"
                if token_position < prompt_len:
                    token_id = prompt_ids[token_position]
                else:
                    output_offset = token_position - prompt_len
                    token_id = output_ids[output_offset] if output_offset < len(output_ids) else ""

                for layer_id in range(num_layers):
                    for topk_slot in range(top_k):
                        expert_id = int(routed_arr[token_position, layer_id, topk_slot])
                        dst_rank = expert_to_rank(
                            expert_id,
                            num_experts=max(num_experts, expert_id + 1),
                            num_ranks=world_size,
                            placement=placement,
                        )
                        flow_counts[
                            (iteration, layer_id, rank, dst_rank, expert_id, token_phase)
                        ] += 1
                        if token_writer is not None:
                            token_writer.writerow(
                                {
                                    "iteration": iteration,
                                    "src_rank": rank,
                                    "request_index": request_index,
                                    "request_id": request_id,
                                    "completion_index": completion_index,
                                    "token_position": token_position,
                                    "token_phase": token_phase,
                                    "token_id": token_id,
                                    "layer_id": layer_id,
                                    "topk_slot": topk_slot,
                                    "expert_id": expert_id,
                                    "dst_rank": dst_rank,
                                    "measurement_origin": "vllm_return_routed_experts",
                                }
                            )
                        token_rows += 1

    return request_rows, token_rows, missing_routed


def write_flow_rows(
    path: Path,
    flow_counts: dict[tuple[int, int, int, int, int, str], int],
    *,
    hidden_size: int,
    dtype_bytes: int,
) -> int:
    fieldnames = [
        "iteration",
        "layer_id",
        "src_rank",
        "dst_rank",
        "expert_id",
        "token_phase",
        "token_count",
        "payload_bytes",
        "measurement_origin",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        rows = 0
        for key, count in sorted(flow_counts.items()):
            iteration, layer_id, src_rank, dst_rank, expert_id, token_phase = key
            writer.writerow(
                {
                    "iteration": iteration,
                    "layer_id": layer_id,
                    "src_rank": src_rank,
                    "dst_rank": dst_rank,
                    "expert_id": expert_id,
                    "token_phase": token_phase,
                    "token_count": count,
                    "payload_bytes": count * hidden_size * dtype_bytes,
                    "measurement_origin": "vllm_return_routed_experts",
                }
            )
            rows += 1
    return rows


def write_raw_npz(path: Path, raw_records: list[dict[str, Any]]) -> None:
    arrays: dict[str, Any] = {}
    manifest: list[dict[str, Any]] = []
    for record in raw_records:
        key = record["key"]
        arrays[f"{key}_routed_experts"] = record["array"]
        arrays[f"{key}_prompt_token_ids"] = record["prompt_token_ids"]
        arrays[f"{key}_output_token_ids"] = record["output_token_ids"]
        manifest.append(
            {
                "key": key,
                "request_id": record["request_id"],
                "request_index": record["request_index"],
                "completion_index": record["completion_index"],
                "shape": list(record["array"].shape),
            }
        )
    arrays["manifest_json"] = np.asarray(json.dumps(manifest))
    np.savez_compressed(path, **arrays)


def main(args: argparse.Namespace) -> None:
    rank, local_rank, world_size = rank_env()
    args.routed_output_dir.mkdir(parents=True, exist_ok=True)
    paths = routed_artifact_paths(args.routed_output_dir, args.routed_prefix, rank)

    engine_args = EngineArgs.from_cli_args(args)
    engine_args.enable_return_routed_experts = True

    from vllm import LLM, SamplingParams

    llm = LLM.from_engine_args(engine_args)
    assert llm.llm_engine.model_config.max_model_len >= (
        args.input_len + args.output_len
    ), "max_model_len must cover input_len + output_len"

    sampling_params = SamplingParams(
        n=args.n,
        temperature=1.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.output_len,
        detokenize=not args.disable_detokenize,
    )
    rng = np.random.default_rng(args.prompt_seed)
    dummy_prompt_token_ids = rng.integers(
        0, 10000, size=(args.batch_size, args.input_len), dtype=np.int32
    )
    dummy_prompts: list[PromptType] = [
        {"prompt_token_ids": batch} for batch in dummy_prompt_token_ids.tolist()
    ]

    def llm_generate() -> list[Any] | None:
        if not args.use_beam_search:
            return llm.generate(dummy_prompts, sampling_params=sampling_params, use_tqdm=False)
        llm.beam_search(
            dummy_prompts,
            BeamSearchParams(
                beam_width=args.n,
                max_tokens=args.output_len,
                ignore_eos=True,
            ),
        )
        return None

    def run_to_completion() -> tuple[float, list[Any] | None]:
        start_time = time.perf_counter()
        outputs = llm_generate()
        end_time = time.perf_counter()
        return end_time - start_time, outputs

    if rank == 0:
        print("Warming up...")
    for _ in tqdm(
        range(args.num_iters_warmup),
        desc=f"Warmup iterations rank {rank}",
        disable=rank != 0,
    ):
        run_to_completion()

    token_fieldnames = [
        "iteration",
        "src_rank",
        "request_index",
        "request_id",
        "completion_index",
        "token_position",
        "token_phase",
        "token_id",
        "layer_id",
        "topk_slot",
        "expert_id",
        "dst_rank",
        "measurement_origin",
    ]
    request_fieldnames = [
        "iteration",
        "src_rank",
        "request_index",
        "request_id",
        "completion_index",
        "prompt_len",
        "output_len",
        "routed_seq_len",
        "num_layers",
        "top_k",
        "missing_routed_experts",
    ]

    latencies: list[float] = []
    raw_records: list[dict[str, Any]] = []
    flow_counts: dict[tuple[int, int, int, int, int, str], int] = defaultdict(int)
    total_request_rows = 0
    total_token_rows = 0
    total_missing = 0

    token_handle = (
        gzip.open(paths["tokens"], "wt", newline="") if args.routed_token_csv else None
    )
    try:
        token_writer = (
            write_csv_header(token_handle, token_fieldnames)
            if token_handle is not None
            else None
        )
        with paths["requests"].open("w", newline="") as req_handle:
            request_writer = write_csv_header(req_handle, request_fieldnames)
            for iteration in tqdm(
                range(args.num_iters),
                desc=f"Bench iterations rank {rank}",
                disable=rank != 0,
            ):
                latency, outputs = run_to_completion()
                latencies.append(latency)
                if outputs is not None:
                    rows = persist_routed_outputs(
                        outputs=outputs,
                        iteration=iteration,
                        rank=rank,
                        world_size=world_size,
                        placement=getattr(args, "expert_placement_strategy", "linear"),
                        hidden_size=args.hidden_size,
                        dtype_bytes=args.dtype_bytes,
                        token_writer=token_writer,
                        request_writer=request_writer,
                        raw_records=raw_records,
                        flow_counts=flow_counts,
                    )
                    req_rows, token_rows, missing = rows
                    total_request_rows += req_rows
                    total_token_rows += token_rows
                    total_missing += missing
    finally:
        if token_handle is not None:
            token_handle.close()

    latencies_arr = np.asarray(latencies, dtype=np.float64)
    percentages = [10, 25, 50, 75, 90, 99]
    percentiles = np.percentile(latencies_arr, percentages) if latencies else []
    results = {
        "avg_latency": float(np.mean(latencies_arr)) if latencies else None,
        "latencies": latencies_arr.tolist(),
        "percentiles": dict(zip(percentages, np.asarray(percentiles).tolist())),
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "enable_return_routed_experts": True,
    }

    rank_json = (
        Path(args.output_json).with_suffix(f".rank{rank}.json")
        if args.output_json
        else args.routed_output_dir / f"{args.routed_prefix}_latency_rank{rank}.json"
    )
    rank_json.write_text(json.dumps(results, indent=2) + "\n")
    if args.output_json and rank == 0:
        Path(args.output_json).write_text(json.dumps(results, indent=2) + "\n")
        save_to_pytorch_benchmark_format(args, results)

    flow_rows = write_flow_rows(
        paths["flows"],
        flow_counts,
        hidden_size=args.hidden_size,
        dtype_bytes=args.dtype_bytes,
    )
    write_raw_npz(paths["npz"], raw_records)

    summary = {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "request_rows": total_request_rows,
        "token_assignment_rows": total_token_rows,
        "flow_rows": flow_rows,
        "missing_routed_experts": total_missing,
        "raw_records": len(raw_records),
        "artifacts": {name: str(path) for name, path in paths.items()},
        "notes": [
            "token_position follows vLLM's returned routed_experts sequence.",
            "The final sampled token may not have a corresponding forward-pass route.",
            "src_rank is the torchrun rank that emitted this routed_experts output.",
        ],
    }
    paths["summary"].write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Avg latency rank {rank}: {results['avg_latency']} seconds")
    print(f"Routed expert artifacts rank {rank}: {args.routed_output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_cli_args(parser)
    main(parser.parse_args())
