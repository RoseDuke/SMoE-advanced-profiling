# SMoE Advanced Profiling

This directory contains the next profiling path for building a more faithful
MoE runtime model. It keeps output separate from the older
`mixtral_inference/vllm_ep_nsys` directory.

## Run

Interactive run:

```bash
bash SMoE-advanced-profiling/scripts/profile_advanced_moe.sh
```

Cluster submission:

```bash
qsub SMoE-advanced-profiling/qsub_advanced_moe.sh
```

Default output:

```text
SMoE-advanced-profiling/runs/<run_name>/
  raw/
    <run_name>.nsys-rep
    <run_name>.sqlite
  analysis/
    nvtx_moe_parent_ranges.csv
    nvtx_moe_phase_ranges.csv
    router_expert_counts.csv
    advanced_expert_flows.csv
    routed_expert_flows.csv
    routed_request_summary.csv
    routed_rank_summary.csv
    routed_profile_manifest.json
    routed_capture_coverage.md
    phase_barrier_waits.csv
    moe_parent_skew.csv
    moe_phase_kernel_skew.csv
    annotation_coverage.md
    manifest.json
  routed/
    routed_experts_tokens_rank<rank>.csv.gz
    routed_experts_flows_rank<rank>.csv
    routed_experts_requests_rank<rank>.csv
    routed_experts_raw_rank<rank>.npz
    routed_experts_summary_rank<rank>.json
  profile.log
  <run_name>.json
```

## What Changed

The advanced profiler enables the local vLLM Mixtral NVTX annotations needed by
the next simulator:

```text
VLLM_MIXTRAL_MOE_NVTX=1
VLLM_MIXTRAL_MOE_NVTX_COUNTS=1
VLLM_MIXTRAL_MOE_NVTX_PHASES=1
```

It also disables alternate parent wrappers by default:

```text
VLLM_MIXTRAL_MOE_NVTX_WRAPPER=0
VLLM_MIXTRAL_MOE_NVTX_FUSED_LAYER=0
```

This avoids duplicate `vllm_mixtral_moe:*` parent ranges while preserving nested
phase ranges.

By default the advanced script now uses `PROFILE_DRIVER=routed`, a local driver
that mirrors `vllm bench latency` while forcing:

```text
--enable-return-routed-experts
```

This keeps the older scripts in `mixtral_inference/` unchanged and writes the
extra routed-expert artifacts under the new run's `routed/` directory. To use
the original vLLM benchmark driver on this new path, run with:

```bash
PROFILE_DRIVER=bench bash SMoE-advanced-profiling/scripts/profile_advanced_moe.sh
```

## Artifacts

`nvtx_moe_parent_ranges.csv`
: Absolute MoE parent NVTX ranges with `decode_call`, `layer_id`, rank, token
count, duration, and true `expert_counts` when available.

`nvtx_moe_phase_ranges.csv`
: Absolute and parent-relative phase ranges for `prepare_dispatch`,
`expert_compute`, and `finalize_combine`.

`router_expert_counts.csv`
: True router expert-count rows expanded by `(decode_call, layer, src_rank,
expert_id)`. These replace the previous count estimates when the profile was
captured with `VLLM_MIXTRAL_MOE_NVTX_COUNTS=1`.

`advanced_expert_flows.csv`
: Chunk-level SmartNIC replay input derived from true router counts. Each row is
grouped by source rank, destination rank, and expert.

`routed_expert_flows.csv`
: Token-level routed-expert replay input grouped by iteration, layer, source
rank, destination rank, expert, and prompt/decode phase. This is derived from
vLLM's returned `routed_experts`, not from stringified NVTX counts.

`routed_experts_tokens_rank<rank>.csv.gz`
: Per-rank token assignment rows with request id, token position, layer, top-k
slot, expert id, and inferred destination rank.

`routed_experts_raw_rank<rank>.npz`
: Raw returned routed-experts arrays plus prompt/output token ids for exact
replay or custom post-processing.

`phase_barrier_waits.csv`
: Inferred barrier-wait/skew rows from absolute phase end times.

`moe_parent_skew.csv` and `moe_phase_kernel_skew.csv`
: Compatibility outputs from the existing Nsight analyzers.

`annotation_coverage.md`
: A plain-English report of what was captured and what is still missing for a
full runtime model.

## Analyze Existing SQLite

You can run the analyzer without a new GPU profile:

```bash
VLLM_ENV=/projectnb/caad/shiningy/.conda/envs/vllm_ep

${VLLM_ENV}/bin/python SMoE-advanced-profiling/scripts/analyze_advanced_moe_profile.py \
  --sqlite mixtral_inference/vllm_ep_nsys/mixtral_ep_a2a_dp2_tp2_bs64_out16_linear_allgather_reducescatter_phase_newnode \
  --out SMoE-advanced-profiling/runs/existing_bs64_analysis/analysis \
  --num-ranks 4 \
  --placement linear
```

Older profiles may not contain true `expert_counts`; in that case
`router_expert_counts.csv` and `advanced_expert_flows.csv` will contain only
headers. Re-run advanced profiling to collect counts.

## Remaining Required Annotations

This profiling path improves the data enough to replace estimated expert counts,
and the routed driver adds token-level expert identity. It still does not
capture everything needed for a complete runtime model:

- true packet/chunk send start, send end, receive timestamps;
- credit consume/return events;
- receiver queue depth and receiver expert service start/end;
- true per-token router-ready timestamps inside a batched GPU kernel;
- explicit cross-batch dependency edges for batch overlap.
