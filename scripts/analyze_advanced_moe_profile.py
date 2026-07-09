#!/usr/bin/env python3
"""Build advanced MoE profiling artifacts from an Nsight SQLite export.

The input profile should be collected with:
  VLLM_MIXTRAL_MOE_NVTX=1
  VLLM_MIXTRAL_MOE_NVTX_COUNTS=1
  VLLM_MIXTRAL_MOE_NVTX_PHASES=1

Outputs are designed for the next SmartNIC/MoE runtime model. They preserve
absolute NVTX timing, true router expert counts when present, per-phase timing,
and a coverage report describing what is still missing.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


PARENT_RE = re.compile(
    r"^vllm_mixtral_moe:(?P<layer>.*):ep_rank=(?P<rank>\d+):"
    r"tokens=(?P<tokens>\d+)(?::expert_counts=(?P<counts>\[.*\]))?$"
)

PHASE_RE = re.compile(
    r"^vllm_mixtral_moe_phase:(?P<phase>[^:]+):ep_rank=(?P<rank>\d+):"
    r"tokens=(?P<tokens>\d+)$"
)

LAYER_ID_RE = re.compile(r"model\.layers\.(?P<layer_id>\d+)")


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def choose_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def load_string_ids(conn: sqlite3.Connection) -> dict[int, str]:
    if not table_exists(conn, "StringIds"):
        return {}
    cols = table_columns(conn, "StringIds")
    id_col = choose_column(cols, ("id", "ID"))
    value_col = choose_column(cols, ("value", "string", "name"))
    if not id_col or not value_col:
        return {}
    return {
        int(row[0]): str(row[1])
        for row in conn.execute(f'SELECT "{id_col}", "{value_col}" FROM "StringIds"')
    }


def resolve_text(value: Any, string_ids: dict[int, str]) -> str | None:
    if value is None:
        return None
    if isinstance(value, int) and value in string_ids:
        return string_ids[value]
    return str(value)


def layer_id_from_name(layer: str, fallback_map: dict[str, int]) -> int:
    match = LAYER_ID_RE.search(layer)
    if match:
        return int(match.group("layer_id"))
    if layer not in fallback_map:
        fallback_map[layer] = len(fallback_map)
    return fallback_map[layer]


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


def read_nvtx_events(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not table_exists(conn, "NVTX_EVENTS"):
        raise SystemExit("NVTX_EVENTS table not found. Re-profile with --trace=cuda,nvtx.")

    cols = table_columns(conn, "NVTX_EVENTS")
    start_col = choose_column(cols, ("start", "startNs", "Start"))
    end_col = choose_column(cols, ("end", "endNs", "End"))
    text_col = choose_column(cols, ("text", "Text", "message", "name"))
    text_id_col = choose_column(cols, ("textId", "textID", "nameId"))
    tid_col = choose_column(cols, ("globalTid", "globalThreadId"))
    if not start_col or not end_col or not (text_col or text_id_col):
        raise SystemExit(f"Unsupported NVTX_EVENTS schema: {cols}")

    selected_text = f'"{text_col}" AS text' if text_col else "NULL AS text"
    selected_text_id = f'"{text_id_col}" AS text_id' if text_id_col else "NULL AS text_id"
    selected_tid = f'"{tid_col}" AS global_tid' if tid_col else "NULL AS global_tid"
    query = (
        f'SELECT "{start_col}" AS start, "{end_col}" AS end, '
        f"{selected_text}, {selected_text_id}, {selected_tid} "
        f'FROM "NVTX_EVENTS" WHERE "{end_col}" > "{start_col}"'
    )

    string_ids = load_string_ids(conn)
    parents: list[dict[str, Any]] = []
    phases: list[dict[str, Any]] = []
    for row in conn.execute(query):
        text = resolve_text(row["text"], string_ids)
        if text is None:
            text = resolve_text(row["text_id"], string_ids)
        if not text:
            continue

        start = int(row["start"])
        end = int(row["end"])
        parent_match = PARENT_RE.match(text)
        if parent_match:
            counts_text = parent_match.group("counts")
            parents.append(
                {
                    "start_ns": start,
                    "end_ns": end,
                    "duration_us": (end - start) / 1000.0,
                    "global_tid": row["global_tid"],
                    "layer": parent_match.group("layer"),
                    "rank": int(parent_match.group("rank")),
                    "tokens": int(parent_match.group("tokens")),
                    "expert_counts": ast.literal_eval(counts_text) if counts_text else None,
                    "nvtx_text": text,
                }
            )
            continue

        phase_match = PHASE_RE.match(text)
        if phase_match:
            phases.append(
                {
                    "start_ns": start,
                    "end_ns": end,
                    "duration_us": (end - start) / 1000.0,
                    "global_tid": row["global_tid"],
                    "phase": phase_match.group("phase"),
                    "rank": int(phase_match.group("rank")),
                    "tokens": int(phase_match.group("tokens")),
                    "nvtx_text": text,
                }
            )

    return (
        sorted(parents, key=lambda row: (row["start_ns"], row["layer"], row["rank"])),
        sorted(phases, key=lambda row: (row["start_ns"], row["phase"], row["rank"])),
    )


def assign_decode_calls(parents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_layer_rank: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for parent in parents:
        by_layer_rank[(parent["layer"], parent["rank"])].append(parent)

    assigned: list[dict[str, Any]] = []
    layer_fallback: dict[str, int] = {}
    for (layer, rank), rows in by_layer_rank.items():
        rows.sort(key=lambda row: row["start_ns"])
        for decode_call, row in enumerate(rows):
            out = dict(row)
            out["decode_call"] = decode_call
            out["layer_id"] = layer_id_from_name(layer, layer_fallback)
            assigned.append(out)
    return sorted(assigned, key=lambda row: (row["decode_call"], row["layer_id"], row["rank"]))


def attach_phases(
    parents: list[dict[str, Any]],
    phases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_rank: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for phase in phases:
        by_rank[phase["rank"]].append(phase)
    for values in by_rank.values():
        values.sort(key=lambda row: row["start_ns"])

    attached: list[dict[str, Any]] = []
    for parent in parents:
        for phase in by_rank.get(parent["rank"], []):
            if phase["start_ns"] < parent["start_ns"]:
                continue
            if phase["start_ns"] >= parent["end_ns"]:
                break
            if phase["end_ns"] <= parent["end_ns"]:
                out = dict(phase)
                out["decode_call"] = parent["decode_call"]
                out["layer"] = parent["layer"]
                out["layer_id"] = parent["layer_id"]
                out["parent_start_ns"] = parent["start_ns"]
                out["parent_end_ns"] = parent["end_ns"]
                out["relative_start_us"] = (phase["start_ns"] - parent["start_ns"]) / 1000.0
                out["relative_end_us"] = (phase["end_ns"] - parent["start_ns"]) / 1000.0
                attached.append(out)
    return sorted(attached, key=lambda row: (row["decode_call"], row["layer_id"], row["rank"], row["start_ns"]))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def build_router_count_rows(
    parents: list[dict[str, Any]],
    *,
    placement: str,
    num_ranks: int,
    hidden_size: int,
    dtype_bytes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not parents:
        return [], []
    origin_ns = min(row["start_ns"] for row in parents)
    count_rows: list[dict[str, Any]] = []
    flow_rows: list[dict[str, Any]] = []
    flow_id = 0

    for parent in parents:
        counts = parent.get("expert_counts")
        if not counts:
            continue
        num_experts = len(counts)
        for expert_id, count in enumerate(counts):
            dst_rank = expert_to_rank(
                expert_id,
                num_experts=num_experts,
                num_ranks=num_ranks,
                placement=placement,
            )
            count_rows.append(
                {
                    "decode_call": parent["decode_call"],
                    "layer_id": parent["layer_id"],
                    "layer": parent["layer"],
                    "src_rank": parent["rank"],
                    "expert_id": expert_id,
                    "dst_rank": dst_rank,
                    "token_count": int(count),
                    "topk_assignment_count": int(count),
                    "parent_tokens": parent["tokens"],
                    "router_output_ready_us": f"{(parent['start_ns'] - origin_ns) / 1000.0:.3f}",
                    "measurement_origin": "nvtx_parent_expert_counts",
                }
            )
            if int(count) <= 0:
                continue
            flow_id += 1
            flow_rows.append(
                {
                    "flow_id": f"af{flow_id:08d}",
                    "decode_call": parent["decode_call"],
                    "layer_id": parent["layer_id"],
                    "src_rank": parent["rank"],
                    "dst_rank": dst_rank,
                    "expert_id": expert_id,
                    "token_count": int(count),
                    "payload_bytes": int(count) * hidden_size * dtype_bytes,
                    "ready_time_us": f"{(parent['start_ns'] - origin_ns) / 1000.0:.3f}",
                    "measurement_origin": "true_router_counts_nvtx_parent_start",
                }
            )
    return count_rows, flow_rows


def build_phase_barrier_rows(phases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for phase in phases:
        grouped[(phase["decode_call"], phase["layer_id"], phase["phase"])].append(phase)

    rows: list[dict[str, Any]] = []
    for (decode_call, layer_id, phase), values in sorted(grouped.items()):
        if not values:
            continue
        starts = [row["start_ns"] for row in values]
        ends = [row["end_ns"] for row in values]
        durations = [float(row["duration_us"]) for row in values]
        max_end = max(ends)
        min_end = min(ends)
        max_duration = max(durations)
        min_duration = min(durations)
        straggler = max(values, key=lambda row: row["end_ns"])
        for row in values:
            rows.append(
                {
                    "decode_call": decode_call,
                    "layer_id": layer_id,
                    "phase": phase,
                    "rank": row["rank"],
                    "phase_start_us_from_parent": f"{row['relative_start_us']:.3f}",
                    "phase_end_us_from_parent": f"{row['relative_end_us']:.3f}",
                    "phase_duration_us": f"{row['duration_us']:.3f}",
                    "estimated_barrier_wait_us": f"{(max_end - row['end_ns']) / 1000.0:.3f}",
                    "straggler_rank": straggler["rank"],
                    "end_skew_us": f"{(max_end - min_end) / 1000.0:.3f}",
                    "duration_skew_us": f"{max_duration - min_duration:.3f}",
                    "ranks_observed": len(values),
                    "measurement_origin": "nvtx_phase_absolute_times",
                }
            )
    return rows


def write_coverage_report(
    path: Path,
    *,
    sqlite_path: Path,
    parents: list[dict[str, Any]],
    phases: list[dict[str, Any]],
    count_rows: list[dict[str, Any]],
    flow_rows: list[dict[str, Any]],
    num_ranks: int,
    routed_manifest: dict[str, Any] | None,
) -> None:
    parents_with_counts = sum(1 for row in parents if row.get("expert_counts"))
    phase_names = sorted({row["phase"] for row in phases})
    observed_rank_counts = sorted({row["rank"] for row in parents})
    complete_rank_groups = 0
    grouped: dict[tuple[int, int], set[int]] = defaultdict(set)
    for row in parents:
        grouped[(row["decode_call"], row["layer_id"])].add(row["rank"])
    for ranks in grouped.values():
        if len(ranks) == num_ranks:
            complete_rank_groups += 1

    routed_token_rows = (
        int(routed_manifest.get("token_assignment_rows", 0))
        if routed_manifest is not None
        else 0
    )
    routed_request_rows = (
        int(routed_manifest.get("request_rows", 0))
        if routed_manifest is not None
        else 0
    )
    routed_flow_rows = (
        int(routed_manifest.get("combined_flow_rows", 0))
        if routed_manifest is not None
        else 0
    )

    lines = [
        "# Advanced MoE Profiling Coverage",
        "",
        f"SQLite input: `{sqlite_path}`",
        "",
        "## Captured",
        "",
        f"- MoE parent ranges: {len(parents)}",
        f"- Parent ranges with true expert counts: {parents_with_counts}",
        f"- Nested phase ranges: {len(phases)}",
        f"- Phase names: {', '.join(phase_names) if phase_names else 'none'}",
        f"- Observed ranks: {observed_rank_counts}",
        f"- Complete `(decode_call, layer)` rank groups: {complete_rank_groups}/{len(grouped)}",
        f"- Router expert-count rows: {len(count_rows)}",
        f"- Positive advanced flow rows: {len(flow_rows)}",
        f"- Routed request rows: {routed_request_rows}",
        f"- Routed per-token assignment rows: {routed_token_rows}",
        f"- Routed combined flow rows: {routed_flow_rows}",
        "",
        "## Suitable Uses",
        "",
        "- True count-based rank/expert load imbalance analysis, when expert counts are present.",
        "- Rank/layer/phase absolute timing and barrier-wait estimation.",
        "- Chunk-level SmartNIC replay using true expert counts grouped by source rank, destination rank, and expert.",
        "- Token-level routing replay when routed per-token assignment rows are present.",
        "",
        "## Still Missing For Full Runtime Modeling",
        "",
        "- Packet/chunk send start, send end, receive timestamp, and transport queue depth.",
        "- Receiver-side expert queue depth and service start/end per chunk.",
        "- Credit consume/return events and reason-specific stalls.",
        "- Explicit cross-batch/decode-call dependency edges for batch overlap.",
        "- Baseline collective barrier enter/exit annotations outside inferred phase end skew.",
    ]
    if routed_token_rows <= 0:
        lines.insert(lines.index("- Packet/chunk send start, send end, receive timestamp, and transport queue depth."), "- Per-token identity and original request/sequence id.")
    lines.insert(lines.index("- Packet/chunk send start, send end, receive timestamp, and transport queue depth."), "- True per-token router-ready timestamp inside a batched GPU kernel.")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--num-ranks", type=int, default=4)
    parser.add_argument("--placement", choices=("linear", "round_robin"), default="linear")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--routed-manifest", type=Path, default=None)
    args = parser.parse_args()

    if not args.sqlite.exists():
        raise SystemExit(f"SQLite file does not exist: {args.sqlite}")
    args.out.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.sqlite)
    conn.row_factory = sqlite3.Row
    parents_raw, phases_raw = read_nvtx_events(conn)
    parents = assign_decode_calls(parents_raw)
    phases = attach_phases(parents, phases_raw)
    count_rows, flow_rows = build_router_count_rows(
        parents,
        placement=args.placement,
        num_ranks=args.num_ranks,
        hidden_size=args.hidden_size,
        dtype_bytes=args.dtype_bytes,
    )
    barrier_rows = build_phase_barrier_rows(phases)
    routed_manifest = None
    if args.routed_manifest is not None:
        if args.routed_manifest.exists():
            routed_manifest = json.loads(args.routed_manifest.read_text())
        else:
            print(f"warning: routed manifest not found: {args.routed_manifest}")

    parent_rows = []
    for row in parents:
        parent_rows.append(
            {
                "decode_call": row["decode_call"],
                "layer_id": row["layer_id"],
                "layer": row["layer"],
                "rank": row["rank"],
                "start_ns": row["start_ns"],
                "end_ns": row["end_ns"],
                "duration_us": f"{row['duration_us']:.3f}",
                "tokens": row["tokens"],
                "expert_counts": row["expert_counts"],
                "global_tid": row["global_tid"],
            }
        )

    phase_rows = []
    for row in phases:
        phase_rows.append(
            {
                "decode_call": row["decode_call"],
                "layer_id": row["layer_id"],
                "layer": row["layer"],
                "rank": row["rank"],
                "phase": row["phase"],
                "start_ns": row["start_ns"],
                "end_ns": row["end_ns"],
                "duration_us": f"{row['duration_us']:.3f}",
                "relative_start_us": f"{row['relative_start_us']:.3f}",
                "relative_end_us": f"{row['relative_end_us']:.3f}",
                "tokens": row["tokens"],
                "global_tid": row["global_tid"],
            }
        )

    write_csv(
        args.out / "nvtx_moe_parent_ranges.csv",
        parent_rows,
        [
            "decode_call",
            "layer_id",
            "layer",
            "rank",
            "start_ns",
            "end_ns",
            "duration_us",
            "tokens",
            "expert_counts",
            "global_tid",
        ],
    )
    write_csv(
        args.out / "nvtx_moe_phase_ranges.csv",
        phase_rows,
        [
            "decode_call",
            "layer_id",
            "layer",
            "rank",
            "phase",
            "start_ns",
            "end_ns",
            "duration_us",
            "relative_start_us",
            "relative_end_us",
            "tokens",
            "global_tid",
        ],
    )
    write_csv(
        args.out / "router_expert_counts.csv",
        count_rows,
        [
            "decode_call",
            "layer_id",
            "layer",
            "src_rank",
            "expert_id",
            "dst_rank",
            "token_count",
            "topk_assignment_count",
            "parent_tokens",
            "router_output_ready_us",
            "measurement_origin",
        ],
    )
    write_csv(
        args.out / "advanced_expert_flows.csv",
        flow_rows,
        [
            "flow_id",
            "decode_call",
            "layer_id",
            "src_rank",
            "dst_rank",
            "expert_id",
            "token_count",
            "payload_bytes",
            "ready_time_us",
            "measurement_origin",
        ],
    )
    write_csv(
        args.out / "phase_barrier_waits.csv",
        barrier_rows,
        [
            "decode_call",
            "layer_id",
            "phase",
            "rank",
            "phase_start_us_from_parent",
            "phase_end_us_from_parent",
            "phase_duration_us",
            "estimated_barrier_wait_us",
            "straggler_rank",
            "end_skew_us",
            "duration_skew_us",
            "ranks_observed",
            "measurement_origin",
        ],
    )

    manifest = {
        "sqlite": str(args.sqlite),
        "num_ranks": args.num_ranks,
        "placement": args.placement,
        "hidden_size": args.hidden_size,
        "dtype_bytes": args.dtype_bytes,
        "top_k": args.top_k,
        "parent_ranges": len(parent_rows),
        "phase_ranges": len(phase_rows),
        "router_expert_count_rows": len(count_rows),
        "advanced_expert_flow_rows": len(flow_rows),
        "routed_profile_manifest": str(args.routed_manifest)
        if args.routed_manifest is not None
        else None,
        "routed_request_rows": int(routed_manifest.get("request_rows", 0))
        if routed_manifest is not None
        else 0,
        "routed_token_assignment_rows": int(
            routed_manifest.get("token_assignment_rows", 0)
        )
        if routed_manifest is not None
        else 0,
        "routed_combined_flow_rows": int(routed_manifest.get("combined_flow_rows", 0))
        if routed_manifest is not None
        else 0,
        "notes": [
            "ready_time_us is parent NVTX start relative to first observed MoE parent range.",
            "advanced_expert_flows are chunk-level true count flows when expert_counts are present.",
            "Routed per-token assignments come from vLLM enable_return_routed_experts when routed_token_assignment_rows > 0.",
            "Network packet timing, receiver queues, credits, and batch dependency edges still require additional runtime annotations.",
        ],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_coverage_report(
        args.out / "annotation_coverage.md",
        sqlite_path=args.sqlite,
        parents=parents,
        phases=phases,
        count_rows=count_rows,
        flow_rows=flow_rows,
        num_ranks=args.num_ranks,
        routed_manifest=routed_manifest,
    )

    print(f"Advanced analysis written to: {args.out}")
    print(f"parent_ranges={len(parent_rows)} phase_ranges={len(phase_rows)}")
    print(f"router_expert_count_rows={len(count_rows)} advanced_expert_flow_rows={len(flow_rows)}")


if __name__ == "__main__":
    main()
