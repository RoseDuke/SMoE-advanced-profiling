#!/usr/bin/env python3
"""Combine per-rank routed expert artifacts from profile_moe_routed_experts.py."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routed-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prefix", default="routed_experts")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    summary_paths = sorted(args.routed_dir.glob(f"{args.prefix}_summary_rank*.json"))
    flow_paths = sorted(args.routed_dir.glob(f"{args.prefix}_flows_rank*.csv"))
    request_paths = sorted(args.routed_dir.glob(f"{args.prefix}_requests_rank*.csv"))
    token_paths = sorted(args.routed_dir.glob(f"{args.prefix}_tokens_rank*.csv.gz"))
    npz_paths = sorted(args.routed_dir.glob(f"{args.prefix}_raw_rank*.npz"))

    summaries = [json.loads(path.read_text()) for path in summary_paths]

    grouped: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for path in flow_paths:
        for row in read_csv_rows(path):
            key = (
                row["iteration"],
                row["layer_id"],
                row["src_rank"],
                row["dst_rank"],
                row["expert_id"],
                row["token_phase"],
            )
            current = grouped.setdefault(
                key,
                {
                    "iteration": int(row["iteration"]),
                    "layer_id": int(row["layer_id"]),
                    "src_rank": int(row["src_rank"]),
                    "dst_rank": int(row["dst_rank"]),
                    "expert_id": int(row["expert_id"]),
                    "token_phase": row["token_phase"],
                    "token_count": 0,
                    "payload_bytes": 0,
                    "measurement_origin": "vllm_return_routed_experts_combined",
                },
            )
            current["token_count"] += int(row["token_count"])
            current["payload_bytes"] += int(row["payload_bytes"])

    flow_rows = sorted(
        grouped.values(),
        key=lambda row: (
            row["iteration"],
            row["layer_id"],
            row["src_rank"],
            row["dst_rank"],
            row["expert_id"],
            row["token_phase"],
        ),
    )
    write_csv(
        args.out / "routed_expert_flows.csv",
        flow_rows,
        [
            "iteration",
            "layer_id",
            "src_rank",
            "dst_rank",
            "expert_id",
            "token_phase",
            "token_count",
            "payload_bytes",
            "measurement_origin",
        ],
    )

    request_rows: list[dict[str, Any]] = []
    for path in request_paths:
        request_rows.extend(read_csv_rows(path))
    write_csv(
        args.out / "routed_request_summary.csv",
        request_rows,
        [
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
        ],
    )

    by_rank_rows = []
    for summary in summaries:
        by_rank_rows.append(
            {
                "rank": summary.get("rank"),
                "request_rows": summary.get("request_rows", 0),
                "token_assignment_rows": summary.get("token_assignment_rows", 0),
                "flow_rows": summary.get("flow_rows", 0),
                "missing_routed_experts": summary.get("missing_routed_experts", 0),
                "raw_records": summary.get("raw_records", 0),
            }
        )
    write_csv(
        args.out / "routed_rank_summary.csv",
        sorted(by_rank_rows, key=lambda row: int(row["rank"])),
        [
            "rank",
            "request_rows",
            "token_assignment_rows",
            "flow_rows",
            "missing_routed_experts",
            "raw_records",
        ],
    )

    phase_totals: dict[str, int] = defaultdict(int)
    for row in flow_rows:
        phase_totals[str(row["token_phase"])] += int(row["token_count"])

    manifest = {
        "routed_dir": str(args.routed_dir),
        "summary_files": [str(path) for path in summary_paths],
        "flow_files": [str(path) for path in flow_paths],
        "request_files": [str(path) for path in request_paths],
        "token_assignment_files": [str(path) for path in token_paths],
        "raw_npz_files": [str(path) for path in npz_paths],
        "request_rows": len(request_rows),
        "combined_flow_rows": len(flow_rows),
        "token_assignment_rows": sum(
            int(summary.get("token_assignment_rows", 0)) for summary in summaries
        ),
        "missing_routed_experts": sum(
            int(summary.get("missing_routed_experts", 0)) for summary in summaries
        ),
        "token_assignment_phase_totals": dict(sorted(phase_totals.items())),
        "notes": [
            "Per-token assignment CSVs remain per-rank and gzip-compressed to avoid a huge combined file.",
            "Combined routed_expert_flows.csv is grouped by iteration/layer/src/dst/expert/token_phase.",
            "Transport packet timing, credit events, and receiver queue depth are not GPU-observed signals here.",
        ],
    }
    manifest_path = args.out / "routed_profile_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    coverage_lines = [
        "# Routed Expert Capture Coverage",
        "",
        f"Routed artifact input: `{args.routed_dir}`",
        "",
        "## Captured",
        "",
        f"- Request rows: {manifest['request_rows']}",
        f"- Per-token assignment rows: {manifest['token_assignment_rows']}",
        f"- Combined flow rows: {manifest['combined_flow_rows']}",
        f"- Missing routed_experts completions: {manifest['missing_routed_experts']}",
        f"- Token assignment files: {len(token_paths)}",
        f"- Raw NPZ files: {len(npz_paths)}",
        "",
        "## Still Not Captured From GPU Runtime",
        "",
        "- Packet/chunk send start, send end, receive timestamp, and transport queue depth.",
        "- Credit consume/return events and reason-specific stalls.",
        "- Receiver-side queue depth and service start/end per chunk.",
        "- True per-token ready timestamps inside a batched GPU kernel.",
    ]
    (args.out / "routed_capture_coverage.md").write_text(
        "\n".join(coverage_lines) + "\n"
    )

    print(f"Combined routed expert artifacts written to: {args.out}")
    print(
        "token_assignment_rows="
        f"{manifest['token_assignment_rows']} combined_flow_rows={len(flow_rows)}"
    )


if __name__ == "__main__":
    main()
