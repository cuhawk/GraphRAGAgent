"""Hierarchy-aware document retrieval ablation benchmark (doc-hierarchy-bench).

Runs a deterministic, offline 4-way retrieval ablation on a multi-section technical
specification corpus (6 specifications, 54 H1 > H2 > H3 sections with multi-row
Markdown tables and explicit cross-section dependency links; 48 hierarchical queries):

  1. ``flat_fixed_512``             - naive 512-character fixed sliding-window chunking (dense)
  2. ``flat_markdown_h2``           - H2-collapsed Markdown export (reproduces docling#1023) + RRF
  3. ``hierarchy_breadcrumb_chunks``- full H1 > H2 > H3 > Table breadcrumbs (docling#287) + RRF
  4. ``hierarchy_plus_hybrid_graph``- hierarchy breadcrumbs + hybrid RRF + late interaction +
                                      structural document/cross-reference graph traversal

Reports exact Recall@5, MRR@10, nDCG@10, Section-Attribution Accuracy (all with seeded
2,000-resample bootstrap 95% confidence intervals), and median/p95 query latency (ms).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal

import numpy as np

from nexusgraph.ingestion.chunking import chunk_document
from nexusgraph.retrieval.bm25 import bm25_scores
from nexusgraph.retrieval.context import content_terms, interaction
from nexusgraph.retrieval.embeddings import HashEmbedder
from nexusgraph.retrieval.service import RRF_K, reciprocal_rank_fusion

StrategyName = Literal[
    "flat_fixed_512",
    "flat_markdown_h2",
    "hierarchy_breadcrumb_chunks",
    "hierarchy_plus_hybrid_graph",
]

STRATEGIES: tuple[StrategyName, ...] = (
    "flat_fixed_512",
    "flat_markdown_h2",
    "hierarchy_breadcrumb_chunks",
    "hierarchy_plus_hybrid_graph",
)

_CROSS_REF_RE = re.compile(r"\[([A-Z0-9-]+)\s*>\s*([^>\]]+?)\s*>\s*([^\]]+?)\]")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class SpecSection:
    doc_id: str
    h1: str
    h2: str
    h3: str
    code: str
    summary_fact: str
    table_rows: tuple[tuple[str, str, str, str, str], ...]
    cross_ref: tuple[str, str, str] | None = None
    cross_ref_reason: str = ""

    @property
    def breadcrumb(self) -> str:
        return f"{self.h1} > {self.h2} > {self.h3}"


@dataclass(frozen=True)
class SpecDocument:
    doc_id: str
    h1: str
    markdown: str
    sections: tuple[SpecSection, ...]


@dataclass(frozen=True)
class HierarchyQuery:
    query_id: str
    category: Literal[
        "scoped_subsection",
        "nested_table_lookup",
        "deep_breadcrumb_disambiguation",
        "cross_section_dependency",
    ]
    question: str
    gold_sections: tuple[str, ...]
    primary_section: str


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: str
    doc_id: str
    raw_text: str
    indexed_text: str
    emitted_breadcrumb: str
    true_section: str
    has_table: bool
    outgoing_refs: tuple[str, ...]


@dataclass(frozen=True)
class StrategyMetrics:
    strategy: StrategyName
    queries: int
    chunks_indexed: int
    recall_at_5: float
    recall_at_5_ci_low: float
    recall_at_5_ci_high: float
    mrr_at_10: float
    mrr_at_10_ci_low: float
    mrr_at_10_ci_high: float
    ndcg_at_10: float
    ndcg_at_10_ci_low: float
    ndcg_at_10_ci_high: float
    section_attribution_acc: float
    section_attribution_ci_low: float
    section_attribution_ci_high: float
    median_latency_ms: float
    p95_latency_ms: float


# ---------------------------------------------------------------------------
# Realistic multi-section technical specification corpus (6 docs, 54 sections)
# ---------------------------------------------------------------------------


def _build_table_rows(
    prefix: str, base_ms: int, cap: int, retry_mode: str, extra_param: tuple[str, str, str]
) -> tuple[tuple[str, str, str, str, str], ...]:
    param_name, param_default, param_cap = extra_param
    return (
        (f"{prefix}_queue_depth", "steady", str(cap // 4), str(cap), "shed_excess"),
        (f"{prefix}_batch_window_ms", "steady", str(base_ms), str(base_ms * 4), "flush_partial"),
        (f"{prefix}_watermark_pct", "burst", "72%", "90%", "apply_throttle"),
        (f"{prefix}_retry_budget", retry_mode, "3", "6", "backoff_jitter"),
        (f"{prefix}_lease_ttl_ms", "steady", str(base_ms * 10), str(base_ms * 30), "renew_lease"),
        (f"{prefix}_drain_grace_ms", "drain", str(base_ms * 5), str(base_ms * 15), "force_close"),
        (param_name, "strict", param_default, param_cap, "escalate_alert"),
        (f"{prefix}_checksum_stride", "verify", "4096B", "16384B", "quarantine_block"),
    )


def build_spec_corpus() -> tuple[list[SpecDocument], list[HierarchyQuery]]:
    """Construct a deterministic 6-spec (54-section) hierarchical corpus and 48 queries."""
    doc_defs: list[
        tuple[
            str,
            str,
            list[
                tuple[
                    str,
                    list[
                        tuple[
                            str,
                            str,
                            str,
                            int,
                            int,
                            str,
                            tuple[str, str, str],
                            tuple[str, str, str] | None,
                            str,
                        ]
                    ],
                ]
            ],
        ]
    ] = [
        (
            "SPEC-01",
            "Distributed Inference Engine Specification",
            [
                (
                    "Prefill Worker Pool",
                    [
                        (
                            "Queue Limits",
                            "INF-PRE-QL",
                            "Admission enforces strict FIFO batching with prompt length buckets "
                            "and rejects oversized arrivals once queue slots saturate.",
                            12,
                            240,
                            "bounded",
                            ("prompt_token_ceiling", "32768 tok", "65536 tok"),
                            None,
                            "",
                        ),
                        (
                            "KV Cache Eviction Policy",
                            "INF-PRE-KV",
                            "Prefix blocks are pinned while active requests prefill and evicted "
                            "by least-recently-used prefix radix subtree under memory pressure.",
                            18,
                            180,
                            "lru",
                            ("radix_pin_horizon_ms", "4500 ms", "12000 ms"),
                            None,
                            "",
                        ),
                        (
                            "Backpressure Thresholds",
                            "INF-PRE-BP",
                            "Ingress routers receive HTTP 429 retry hints before GPU HBM "
                            "utilization"
                            "crosses the hard headroom guard.",
                            22,
                            160,
                            "adaptive",
                            ("hbm_headroom_floor_pct", "14%", "8%"),
                            ("SPEC-05", "Batch Scheduling", "Latency Budgets"),
                            "Ingress shedding aligns directly with offline batch scheduling "
                            "windows.",
                        ),
                    ],
                ),
                (
                    "Decode Worker Pool",
                    [
                        (
                            "Queue Limits",
                            "INF-DEC-QL",
                            "Continuous batching slots reserve contiguous decode lanes and prevent "
                            "prefill bursts from starving token generation.",
                            8,
                            512,
                            "priority",
                            ("concurrent_decode_lanes", "192 lanes", "512 lanes"),
                            None,
                            "",
                        ),
                        (
                            "KV Cache Eviction Policy",
                            "INF-DEC-KV",
                            "Long-context sessions swap dormant KV pages to host RAM before "
                            "triggering deterministic state checkpoint flushes.",
                            15,
                            320,
                            "swap",
                            ("kv_swap_band_gib", "24 GiB", "48 GiB"),
                            ("SPEC-02", "Replication Protocol", "Write Quorum"),
                            "Checkpoint flush durability depends on storage write quorum acks.",
                        ),
                        (
                            "Backpressure Thresholds",
                            "INF-DEC-BP",
                            "Token inter-arrival jitter above budget triggers preemptive KV "
                            "migration to secondary replicas.",
                            10,
                            280,
                            "migrate",
                            ("tpot_jitter_ceiling_ms", "38 ms", "65 ms"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Speculative Draft Pool",
                    [
                        (
                            "Queue Limits",
                            "INF-DRF-QL",
                            "Draft workers maintain tiny lookahead buffers sized for 4-token "
                            "speculative verification trees.",
                            5,
                            128,
                            "drop_stale",
                            ("draft_tree_branch_cap", "4 branches", "8 branches"),
                            None,
                            "",
                        ),
                        (
                            "KV Cache Eviction Policy",
                            "INF-DRF-KV",
                            "Rejected draft branches are reclaimed synchronously after each "
                            "verifier step without touching host swap.",
                            6,
                            96,
                            "immediate",
                            ("draft_acceptance_floor", "0.62", "0.45"),
                            None,
                            "",
                        ),
                        (
                            "Backpressure Thresholds",
                            "INF-DRF-BP",
                            "Speculative decoding automatically disables itself when target "
                            "verifier"
                            "batch utilization exceeds high watermark.",
                            7,
                            112,
                            "bypass",
                            ("spec_bypass_util_pct", "78%", "88%"),
                            ("SPEC-06", "Trace Ingestion Collector", "Sampling Rules"),
                            "Bypass toggles emit high-priority telemetry spans via collector "
                            "sampling.",
                        ),
                    ],
                ),
            ],
        ),
        (
            "SPEC-02",
            "Storage and Replication Specification",
            [
                (
                    "Hot NVMe Tier",
                    [
                        (
                            "Compaction Budgets",
                            "STR-NVME-CB",
                            "Leveled SST compaction caps background NVMe write bandwidth so read "
                            "tail latency stays flat during peak ingestion.",
                            14,
                            400,
                            "paced",
                            ("nvme_compaction_mbps", "420 MB/s", "750 MB/s"),
                            None,
                            "",
                        ),
                        (
                            "Failover Table",
                            "STR-NVME-FT",
                            "Local RAID stripe faults promote warm mirror extents automatically "
                            "within two heartbeat intervals.",
                            16,
                            200,
                            "mirror",
                            ("stripe_rebuild_iops", "18000 IOPS", "32000 IOPS"),
                            None,
                            "",
                        ),
                        (
                            "Checksum Verification",
                            "STR-NVME-CV",
                            "Every 4 KiB page carries an XXH3-64 trailer verified inline on "
                            "every random read and scrub pass.",
                            11,
                            300,
                            "scrub",
                            ("inline_scrub_period_hr", "6 hr", "24 hr"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Warm Object Tier",
                    [
                        (
                            "Compaction Budgets",
                            "STR-OBJ-CB",
                            "Multipart segment merges consolidate small immutable parquet shards "
                            "into 256 MiB cold-friendly bundles.",
                            45,
                            180,
                            "batched",
                            ("parquet_merge_target_mib", "256 MiB", "512 MiB"),
                            None,
                            "",
                        ),
                        (
                            "Failover Table",
                            "STR-OBJ-FT",
                            "Cross-AZ object store 503 responses fall back to regional "
                            "read-through"
                            "caches with exponential jitter.",
                            60,
                            140,
                            "fallback",
                            ("object_read_hedge_ms", "180 ms", "450 ms"),
                            None,
                            "",
                        ),
                        (
                            "Checksum Verification",
                            "STR-OBJ-CV",
                            "Manifest uploads validate SHA-256 segment digests before flipping the "
                            "atomic catalog pointer.",
                            50,
                            120,
                            "digest",
                            ("manifest_digest_algo", "SHA-256", "BLAKE3"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Replication Protocol",
                    [
                        (
                            "Write Quorum",
                            "STR-REP-WQ",
                            "Synchronous commits require W=3 of 5 voting replicas to persist an "
                            "fsync WAL barrier before returning client acknowledgment.",
                            9,
                            360,
                            "quorum",
                            ("sync_quorum_replicas", "3 of 5", "4 of 5"),
                            ("SPEC-04", "Region EU-Central", "Recovery Objectives"),
                            "Quorum durability guarantees bound regional RPO targets.",
                        ),
                        (
                            "Failover Table",
                            "STR-REP-FT",
                            "Leader lease expiry triggers deterministic Raft term election with "
                            "pre-vote protection against partitioned nodes.",
                            13,
                            220,
                            "raft",
                            ("leader_election_ms", "850 ms", "2400 ms"),
                            None,
                            "",
                        ),
                        (
                            "Snapshot Sync",
                            "STR-REP-SS",
                            "Lagging followers stream compressed delta snapshots throttled to "
                            "avoid"
                            "saturating cross-rack fabric links.",
                            30,
                            260,
                            "stream",
                            ("snapshot_fabric_cap_mbps", "640 MB/s", "1000 MB/s"),
                            ("SPEC-04", "Region AP-South", "Recovery Objectives"),
                            "Cross-region follower catchup dictates AP-South recovery windows.",
                        ),
                    ],
                ),
            ],
        ),
        (
            "SPEC-03",
            "Query Planner and Vector Index Specification",
            [
                (
                    "HNSW Graph Index",
                    [
                        (
                            "Memory Budgets",
                            "QRY-HNSW-MB",
                            "Upper graph layers remain resident in pinned RAM while layer-0 "
                            "neighbor lists respect strict per-shard heap caps.",
                            6,
                            480,
                            "pinned",
                            ("hnsw_ram_cap_gib", "32 GiB", "64 GiB"),
                            None,
                            "",
                        ),
                        (
                            "Recall Tuning Table",
                            "QRY-HNSW-RT",
                            "Search beam width scales dynamically with filter selectivity to hold "
                            "recall above target without blowing p99 budgets.",
                            7,
                            360,
                            "beam",
                            ("hnsw_ef_search", "128", "384"),
                            None,
                            "",
                        ),
                        (
                            "Spillover Rules",
                            "QRY-HNSW-SR",
                            "When shard memory exceeds 88% utilization, read-only cold partitions "
                            "evict vector payloads to NVMe.",
                            9,
                            200,
                            "evict",
                            ("cold_shard_spill_pct", "88%", "94%"),
                            ("SPEC-02", "Hot NVMe Tier", "Compaction Budgets"),
                            "Spilled vector partitions share bandwidth with Hot NVMe compaction.",
                        ),
                    ],
                ),
                (
                    "DiskANN Partition Index",
                    [
                        (
                            "Memory Budgets",
                            "QRY-DANN-MB",
                            "Product-quantized codebooks fit inside L3-friendly RAM slices while "
                            "full-precision vectors stream from NVMe blocks.",
                            14,
                            320,
                            "pq_cache",
                            ("pq_codebook_mib", "512 MiB", "1024 MiB"),
                            None,
                            "",
                        ),
                        (
                            "Recall Tuning Table",
                            "QRY-DANN-RT",
                            "Beam IO width balances asynchronous io_uring page fetches against "
                            "candidate rerank accuracy.",
                            16,
                            280,
                            "uring",
                            ("diskann_beam_width", "8 pages", "24 pages"),
                            None,
                            "",
                        ),
                        (
                            "Spillover Rules",
                            "QRY-DANN-SR",
                            "Oversized multi-tenant partitions split automatically along k-means "
                            "centroids once node count passes limit.",
                            20,
                            240,
                            "split",
                            ("partition_split_nodes", "2500000", "4000000"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Hybrid Fusion Planner",
                    [
                        (
                            "Memory Budgets",
                            "QRY-HYB-MB",
                            "Candidate score tables allocate bounded per-query scratch arenas so "
                            "concurrent fans never trigger GC spikes.",
                            8,
                            400,
                            "arena",
                            ("fusion_arena_kib", "1024 KiB", "4096 KiB"),
                            None,
                            "",
                        ),
                        (
                            "Reranker Cascade",
                            "QRY-HYB-RC",
                            "Reciprocal rank fusion merges top-40 dense and sparse lists before "
                            "token-level late interaction rescores the final top-20.",
                            11,
                            300,
                            "cascade",
                            ("rerank_cutoff_depth", "20 docs", "40 docs"),
                            ("SPEC-05", "Production Serving Stage", "Latency Budgets"),
                            "Cascade depth is capped by production serving end-to-end p99 SLO.",
                        ),
                        (
                            "Spillover Rules",
                            "QRY-HYB-SR",
                            "Queries exceeding fusion timeout bypass late interaction and return "
                            "pure RRF order with partial-mode telemetry.",
                            12,
                            220,
                            "degrade",
                            ("fusion_degrade_ms", "42 ms", "85 ms"),
                            None,
                            "",
                        ),
                    ],
                ),
            ],
        ),
        (
            "SPEC-04",
            "Regional Operations and SLA Specification",
            [
                (
                    "Region EU-Central",
                    [
                        (
                            "Traffic Quotas",
                            "OPS-EU-TQ",
                            "Frankfurt ingress enforces per-workspace token-bucket ceilings and "
                            "burst credits calibrated for European business-hour peaks.",
                            10,
                            600,
                            "bucket",
                            ("eu_peak_qps_limit", "4200 QPS", "6000 QPS"),
                            None,
                            "",
                        ),
                        (
                            "Failover Table",
                            "OPS-EU-FT",
                            "Primary zone outage shifts active-active traffic across eu-central-1b "
                            "and eu-central-1c via weighted DNS health probes.",
                            15,
                            300,
                            "dns_shift",
                            ("eu_dns_ttl_sec", "15 s", "45 s"),
                            None,
                            "",
                        ),
                        (
                            "Recovery Objectives",
                            "OPS-EU-RO",
                            "Strict regional compliance enforces zero-data-loss RPO=0 and rapid "
                            "automated failover under four minutes.",
                            12,
                            240,
                            "strict_rpo",
                            ("eu_rto_target_sec", "180 s", "240 s"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Region US-East",
                    [
                        (
                            "Traffic Quotas",
                            "OPS-US-TQ",
                            "Northern Virginia edge gateways absorb global batch spikes with "
                            "higher sustained concurrency ceilings.",
                            9,
                            960,
                            "burst",
                            ("us_peak_qps_limit", "8500 QPS", "12000 QPS"),
                            None,
                            "",
                        ),
                        (
                            "Failover Table",
                            "OPS-US-FT",
                            "Cross-region evacuation drains stateful sessions to US-West after "
                            "three consecutive control-plane probe misses.",
                            14,
                            420,
                            "evacuate",
                            ("us_drain_probe_misses", "3 misses", "5 misses"),
                            None,
                            "",
                        ),
                        (
                            "Recovery Objectives",
                            "OPS-US-RO",
                            "Multi-AZ replication guarantees sub-second journal RPO and 120-second "
                            "automated control-plane RTO.",
                            11,
                            360,
                            "multi_az",
                            ("us_rto_target_sec", "120 s", "180 s"),
                            ("SPEC-02", "Replication Protocol", "Failover Table"),
                            "Control-plane RTO depends on Raft leader election timers.",
                        ),
                    ],
                ),
                (
                    "Region AP-South",
                    [
                        (
                            "Traffic Quotas",
                            "OPS-AP-TQ",
                            "Mumbai edge clusters reserve dedicated low-latency pools for "
                            "interactive inference while queuing bulk indexing.",
                            13,
                            440,
                            "tiered",
                            ("ap_peak_qps_limit", "3100 QPS", "4800 QPS"),
                            None,
                            "",
                        ),
                        (
                            "Failover Table",
                            "OPS-AP-FT",
                            "Subsea fiber degradation reroutes replication traffic over backup "
                            "Singapore transit relays automatically.",
                            24,
                            260,
                            "reroute",
                            ("ap_transit_rtt_cap_ms", "140 ms", "260 ms"),
                            None,
                            "",
                        ),
                        (
                            "Recovery Objectives",
                            "OPS-AP-RO",
                            "Warm standby replicas maintain a 15-second async RPO ceiling and "
                            "300-second cold promotion window.",
                            20,
                            220,
                            "standby",
                            ("ap_rto_target_sec", "300 s", "420 s"),
                            None,
                            "",
                        ),
                    ],
                ),
            ],
        ),
        (
            "SPEC-05",
            "Model Registry and Serving Runtime Specification",
            [
                (
                    "Canary Rollout Stage",
                    [
                        (
                            "Promotion Criteria",
                            "SRV-CAN-PC",
                            "Shadow and 5% canary traffic must observe zero NaN logits and hold "
                            "structured-output parse rate above 99.5% for 60 minutes.",
                            25,
                            200,
                            "gate",
                            ("canary_soak_minutes", "60 min", "180 min"),
                            None,
                            "",
                        ),
                        (
                            "Latency Budgets",
                            "SRV-CAN-LB",
                            "Canary pods enforce tighter TTFT regression gates so slow kernels "
                            "never graduate to full fleet.",
                            18,
                            180,
                            "strict",
                            ("canary_ttft_p95_ms", "290 ms", "410 ms"),
                            None,
                            "",
                        ),
                        (
                            "Rollback Triggers",
                            "SRV-CAN-RT",
                            "Automatic helm revert fires if 5xx error ratio crosses 0.4% over "
                            "two consecutive 1-minute windows.",
                            15,
                            160,
                            "auto_revert",
                            ("canary_5xx_abort_pct", "0.4%", "0.8%"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Production Serving Stage",
                    [
                        (
                            "Promotion Criteria",
                            "SRV-PRD-PC",
                            "Blue-green fleet cutover requires checksum-verified safetensors "
                            "artifacts and warmed KV prefix caches.",
                            20,
                            360,
                            "blue_green",
                            ("fleet_warmup_prompts", "250 prompts", "500 prompts"),
                            None,
                            "",
                        ),
                        (
                            "Latency Budgets",
                            "SRV-PRD-LB",
                            "Interactive serving enforces end-to-end p99 latency under 850 ms "
                            "across retrieval fusion and first-token streaming.",
                            14,
                            480,
                            "slo",
                            ("prod_e2e_p99_ms", "850 ms", "1200 ms"),
                            None,
                            "",
                        ),
                        (
                            "Rollback Triggers",
                            "SRV-PRD-RT",
                            "Traffic drains back to previous immutable revision within 30 seconds "
                            "when p99 breaches twice consecutively.",
                            12,
                            320,
                            "drain_back",
                            ("prod_drain_window_sec", "30 s", "90 s"),
                            ("SPEC-06", "Billing Ledger Exporter", "Export Backoff"),
                            "Revision rollbacks pause metered usage export until receipts "
                            "reconcile.",
                        ),
                    ],
                ),
                (
                    "Batch Scheduling",
                    [
                        (
                            "Promotion Criteria",
                            "SRV-BAT-PC",
                            "Offline evaluation and embedding jobs require validated manifest "
                            "hashes before entering overnight GPU queues.",
                            40,
                            500,
                            "queue",
                            ("batch_manifest_ttl_hr", "12 hr", "48 hr"),
                            None,
                            "",
                        ),
                        (
                            "Latency Budgets",
                            "SRV-BAT-LB",
                            "Asynchronous batch completions target 15-minute SLA windows with "
                            "opportunistic GPU preemption allowed.",
                            90,
                            420,
                            "preempt",
                            ("batch_sla_minutes", "15 min", "45 min"),
                            None,
                            "",
                        ),
                        (
                            "Rollback Triggers",
                            "SRV-BAT-RT",
                            "Checkpointed shard failures replay failed micro-batches without "
                            "restarting completed partitions.",
                            35,
                            300,
                            "checkpoint",
                            ("batch_max_shard_retries", "4 retries", "8 retries"),
                            ("SPEC-01", "Prefill Worker Pool", "Backpressure Thresholds"),
                            "Overnight batch bursts yield immediately when Prefill backpressure "
                            "fires.",
                        ),
                    ],
                ),
            ],
        ),
        (
            "SPEC-06",
            "Telemetry Pipeline and Cost Accounting Specification",
            [
                (
                    "Trace Ingestion Collector",
                    [
                        (
                            "Sampling Rules",
                            "TEL-TRC-SR",
                            "Tail-based sampling retains 100% of error and slow traces while "
                            "head-sampling healthy baseline spans at 10%.",
                            10,
                            800,
                            "tail",
                            ("healthy_head_sample_pct", "10%", "25%"),
                            None,
                            "",
                        ),
                        (
                            "Retention Table",
                            "TEL-TRC-RT",
                            "Raw OpenTelemetry span trees stay hot for 14 days before compacting "
                            "into aggregated latency histograms.",
                            20,
                            500,
                            "ttl",
                            ("trace_hot_retention_days", "14 days", "30 days"),
                            None,
                            "",
                        ),
                        (
                            "Export Backoff",
                            "TEL-TRC-EB",
                            "Collector queues spool to local disk rings if downstream OTLP "
                            "endpoints stall beyond two seconds.",
                            15,
                            400,
                            "disk_ring",
                            ("otlp_spool_ring_gib", "8 GiB", "16 GiB"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Metric Rollup Aggregator",
                    [
                        (
                            "Sampling Rules",
                            "TEL-MET-SR",
                            "DDSketch quantile accumulators merge per-pod histograms every 15 "
                            "seconds with bounded relative error.",
                            15,
                            640,
                            "sketch",
                            ("ddsketch_rel_accuracy", "0.01", "0.02"),
                            None,
                            "",
                        ),
                        (
                            "Retention Table",
                            "TEL-MET-RT",
                            "One-minute rollups persist for 90 days while hourly capacity series "
                            "archive for 365 days.",
                            25,
                            480,
                            "rollup",
                            ("rollup_1m_retention_days", "90 days", "180 days"),
                            None,
                            "",
                        ),
                        (
                            "Export Backoff",
                            "TEL-MET-EB",
                            "Remote-write shards coalesce stale buckets when time-series backend "
                            "returns 429 throttle responses.",
                            18,
                            360,
                            "coalesce",
                            ("remote_write_max_shards", "16 shards", "32 shards"),
                            None,
                            "",
                        ),
                    ],
                ),
                (
                    "Billing Ledger Exporter",
                    [
                        (
                            "Sampling Rules",
                            "TEL-BIL-SR",
                            "Metered token accounting prohibits statistical sampling and records "
                            "100% of completed usage events with idempotency keys.",
                            12,
                            720,
                            "exact",
                            ("billing_sample_rate", "100%", "100%"),
                            ("SPEC-04", "Region EU-Central", "Traffic Quotas"),
                            "Workspace billing caps enforce the EU-Central quota ceiling.",
                        ),
                        (
                            "Retention Table",
                            "TEL-BIL-RT",
                            "Immutable invoice ledger partitions remain queryable for 7 years "
                            "under append-only parquet storage.",
                            30,
                            440,
                            "immutable",
                            ("invoice_retention_years", "7 years", "10 years"),
                            None,
                            "",
                        ),
                        (
                            "Export Backoff",
                            "TEL-BIL-EB",
                            "Failed ledger flush batches retry with deterministic idempotency "
                            "tokens up to 12 attempts before alerting finance ops.",
                            22,
                            320,
                            "idempotent",
                            ("ledger_max_flush_attempts", "12 attempts", "24 attempts"),
                            None,
                            "",
                        ),
                    ],
                ),
            ],
        ),
    ]

    docs: list[SpecDocument] = []
    sections_by_key: dict[tuple[str, str, str], SpecSection] = {}
    all_sections: list[SpecSection] = []

    for doc_id, h1, h2_groups in doc_defs:
        md_lines: list[str] = [f"# {h1}", "", f"Document ID: `{doc_id}`.", ""]
        doc_sections: list[SpecSection] = []
        for h2, h3_items in h2_groups:
            md_lines.extend([f"## {h2}", ""])
            for h3, code, fact, base_ms, cap, rmode, extra_p, xref, xref_reason in h3_items:
                rows = _build_table_rows(
                    code.lower().replace("-", "_"), base_ms, cap, rmode, extra_p
                )
                sec = SpecSection(
                    doc_id=doc_id,
                    h1=h1,
                    h2=h2,
                    h3=h3,
                    code=code,
                    summary_fact=fact,
                    table_rows=rows,
                    cross_ref=xref,
                    cross_ref_reason=xref_reason,
                )
                doc_sections.append(sec)
                all_sections.append(sec)
                sections_by_key[(doc_id, h2, h3)] = sec

                md_lines.extend([f"### {h3}", "", fact, ""])
                if xref is not None:
                    md_lines.append(
                        f"Cross-reference -> [{xref[0]} > {xref[1]} > {xref[2]}]: {xref_reason}"
                    )
                    md_lines.append("")
                md_lines.extend(
                    [
                        "| Parameter | Mode | Default | Hard Cap | Recovery Action |",
                        "| --- | --- | --- | --- | --- |",
                    ]
                )
                for p_name, p_mode, p_def, p_cap, p_act in rows:
                    md_lines.append(f"| `{p_name}` | {p_mode} | {p_def} | {p_cap} | {p_act} |")
                md_lines.append("")

        docs.append(
            SpecDocument(
                doc_id=doc_id,
                h1=h1,
                markdown="\n".join(md_lines),
                sections=tuple(doc_sections),
            )
        )

    # Construct 48 deterministic hierarchical queries across 4 categories (12 per category)
    queries: list[HierarchyQuery] = []

    # Category 1: scoped_subsection (12 queries — identical H3 titles under sibling H2 parents)
    scoped_targets = [
        (
            "SPEC-01",
            "Prefill Worker Pool",
            "Queue Limits",
            "How does Prefill Worker Pool Queue Limits handle FIFO prompt length buckets?",
        ),
        (
            "SPEC-01",
            "Decode Worker Pool",
            "Queue Limits",
            "How does Decode Worker Pool Queue Limits reserve continuous batching lanes?",
        ),
        (
            "SPEC-01",
            "Speculative Draft Pool",
            "Queue Limits",
            "How does Speculative Draft Pool Queue Limits size lookahead verification buffers?",
        ),
        (
            "SPEC-02",
            "Hot NVMe Tier",
            "Compaction Budgets",
            "What does Hot NVMe Tier Compaction Budgets cap for SST write bandwidth?",
        ),
        (
            "SPEC-02",
            "Warm Object Tier",
            "Compaction Budgets",
            "What bundle size does Warm Object Tier Compaction Budgets target for parquet merges?",
        ),
        (
            "SPEC-02",
            "Replication Protocol",
            "Failover Table",
            "How does Replication Protocol Failover Table protect leader election against "
            "partitions?",
        ),
        (
            "SPEC-03",
            "HNSW Graph Index",
            "Memory Budgets",
            "What stays resident in RAM under HNSW Graph Index Memory Budgets?",
        ),
        (
            "SPEC-03",
            "DiskANN Partition Index",
            "Memory Budgets",
            "How does DiskANN Partition Index Memory Budgets cache quantized codebooks?",
        ),
        (
            "SPEC-04",
            "Region EU-Central",
            "Traffic Quotas",
            "How does Region EU-Central Traffic Quotas calibrate Frankfurt peak limits?",
        ),
        (
            "SPEC-04",
            "Region US-East",
            "Traffic Quotas",
            "How does Region US-East Traffic Quotas absorb batch spikes in Northern Virginia?",
        ),
        (
            "SPEC-05",
            "Canary Rollout Stage",
            "Rollback Triggers",
            "When does Canary Rollout Stage Rollback Triggers fire automatic helm revert?",
        ),
        (
            "SPEC-06",
            "Billing Ledger Exporter",
            "Sampling Rules",
            "Why does Billing Ledger Exporter Sampling Rules prohibit statistical sampling?",
        ),
    ]
    for i, (did, h2, h3, q) in enumerate(scoped_targets, 1):
        sec = sections_by_key[(did, h2, h3)]
        queries.append(
            HierarchyQuery(
                query_id=f"HB-SCOPED-{i:02d}",
                category="scoped_subsection",
                question=q,
                gold_sections=(sec.breadcrumb,),
                primary_section=sec.breadcrumb,
            )
        )

    # Category 2: nested_table_lookup (12 queries — row 7 deep inside continuation Markdown tables)
    table_targets = [
        ("SPEC-01", "Prefill Worker Pool", "Queue Limits", "prompt_token_ceiling"),
        ("SPEC-01", "Decode Worker Pool", "KV Cache Eviction Policy", "kv_swap_band_gib"),
        ("SPEC-01", "Speculative Draft Pool", "Backpressure Thresholds", "spec_bypass_util_pct"),
        ("SPEC-02", "Hot NVMe Tier", "Failover Table", "stripe_rebuild_iops"),
        ("SPEC-02", "Warm Object Tier", "Failover Table", "object_read_hedge_ms"),
        ("SPEC-02", "Replication Protocol", "Write Quorum", "sync_quorum_replicas"),
        ("SPEC-03", "HNSW Graph Index", "Recall Tuning Table", "hnsw_ef_search"),
        ("SPEC-03", "DiskANN Partition Index", "Recall Tuning Table", "diskann_beam_width"),
        ("SPEC-04", "Region EU-Central", "Recovery Objectives", "eu_rto_target_sec"),
        ("SPEC-04", "Region AP-South", "Failover Table", "ap_transit_rtt_cap_ms"),
        ("SPEC-05", "Production Serving Stage", "Latency Budgets", "prod_e2e_p99_ms"),
        ("SPEC-06", "Metric Rollup Aggregator", "Retention Table", "rollup_1m_retention_days"),
    ]
    for i, (did, h2, h3, param) in enumerate(table_targets, 1):
        sec = sections_by_key[(did, h2, h3)]
        q = (
            f"In {sec.h1} under {h2} {h3}, what are the default and hard cap "
            f"values for `{param}` in the parameter table?"
        )
        queries.append(
            HierarchyQuery(
                query_id=f"HB-TABLE-{i:02d}",
                category="nested_table_lookup",
                question=q,
                gold_sections=(sec.breadcrumb,),
                primary_section=sec.breadcrumb,
            )
        )

    # Category 3: deep_breadcrumb_disambiguation (12 queries — full H1 > H2 > H3 scope needed)
    deep_targets = [
        (
            "SPEC-01",
            "Prefill Worker Pool",
            "KV Cache Eviction Policy",
            "In Distributed Inference Engine Specification Prefill Worker Pool KV Cache "
            "Eviction Policy, what is the watermark burst throttle and radix pin horizon?",
        ),
        (
            "SPEC-01",
            "Decode Worker Pool",
            "Backpressure Thresholds",
            "In Distributed Inference Engine Specification Decode Worker Pool Backpressure "
            "Thresholds, what is the drain grace window and tpot jitter ceiling?",
        ),
        (
            "SPEC-02",
            "Hot NVMe Tier",
            "Checksum Verification",
            "In Storage and Replication Specification Hot NVMe Tier Checksum Verification, what "
            "inline scrub period and checksum stride apply?",
        ),
        (
            "SPEC-02",
            "Warm Object Tier",
            "Checksum Verification",
            "In Storage and Replication Specification Warm Object Tier Checksum Verification, "
            "which manifest digest algorithm and lease TTL apply?",
        ),
        (
            "SPEC-02",
            "Replication Protocol",
            "Snapshot Sync",
            "In Storage and Replication Specification Replication Protocol Snapshot Sync, what "
            "snapshot fabric cap and batch window apply?",
        ),
        (
            "SPEC-03",
            "HNSW Graph Index",
            "Spillover Rules",
            "In Query Planner and Vector Index Specification HNSW Graph Index Spillover Rules, "
            "what cold shard spill percentage triggers eviction?",
        ),
        (
            "SPEC-03",
            "DiskANN Partition Index",
            "Spillover Rules",
            "In Query Planner and Vector Index Specification DiskANN Partition Index Spillover "
            "Rules, at what node count do partitions split?",
        ),
        (
            "SPEC-03",
            "Hybrid Fusion Planner",
            "Spillover Rules",
            "In Query Planner and Vector Index Specification Hybrid Fusion Planner Spillover "
            "Rules, what fusion degrade latency bypasses reranking?",
        ),
        (
            "SPEC-04",
            "Region US-East",
            "Failover Table",
            "In Regional Operations and SLA Specification Region US-East Failover Table, how "
            "many probe misses trigger cross-region drain?",
        ),
        (
            "SPEC-05",
            "Canary Rollout Stage",
            "Promotion Criteria",
            "In Model Registry and Serving Runtime Specification Canary Rollout Stage Promotion "
            "Criteria, how long is the canary soak window?",
        ),
        (
            "SPEC-05",
            "Batch Scheduling",
            "Rollback Triggers",
            "In Model Registry and Serving Runtime Specification Batch Scheduling Rollback "
            "Triggers, what is the maximum shard retry count?",
        ),
        (
            "SPEC-06",
            "Trace Ingestion Collector",
            "Export Backoff",
            "In Telemetry Pipeline and Cost Accounting Specification Trace Ingestion Collector "
            "Export Backoff, how large is the OTLP local disk spool ring?",
        ),
    ]
    for i, (did, h2, h3, q) in enumerate(deep_targets, 1):
        sec = sections_by_key[(did, h2, h3)]
        queries.append(
            HierarchyQuery(
                query_id=f"HB-DEEP-{i:02d}",
                category="deep_breadcrumb_disambiguation",
                question=q,
                gold_sections=(sec.breadcrumb,),
                primary_section=sec.breadcrumb,
            )
        )

    # Category 4: cross_section_dependency (12 queries — follow explicit REFERENCES_SECTION edges!)
    cross_targets: list[tuple[tuple[str, str, str], tuple[str, str, str], str]] = [
        (
            ("SPEC-01", "Decode Worker Pool", "KV Cache Eviction Policy"),
            ("SPEC-02", "Replication Protocol", "Write Quorum"),
            "When Decode Worker Pool KV Cache Eviction Policy flushes swapped KV checkpoints, "
            "how many voting replicas must persist an fsync barrier in the linked downstream "
            "spec?",
        ),
        (
            ("SPEC-01", "Prefill Worker Pool", "Backpressure Thresholds"),
            ("SPEC-05", "Batch Scheduling", "Latency Budgets"),
            "When Prefill Worker Pool Backpressure Thresholds aligns ingress shedding with its "
            "cross-referenced scheduling section, what asynchronous SLA minute window applies?",
        ),
        (
            ("SPEC-01", "Speculative Draft Pool", "Backpressure Thresholds"),
            ("SPEC-06", "Trace Ingestion Collector", "Sampling Rules"),
            "When Speculative Draft Pool Backpressure Thresholds toggles bypass spans, what "
            "healthy head sampling percentage governs the referenced telemetry collector?",
        ),
        (
            ("SPEC-02", "Replication Protocol", "Write Quorum"),
            ("SPEC-04", "Region EU-Central", "Recovery Objectives"),
            "Which regional automated RTO target in seconds is bounded by the Replication "
            "Protocol Write Quorum durability guarantee?",
        ),
        (
            ("SPEC-02", "Replication Protocol", "Snapshot Sync"),
            ("SPEC-04", "Region AP-South", "Recovery Objectives"),
            "What warm standby cold promotion window is dictated by Replication Protocol "
            "Snapshot Sync follower catchup?",
        ),
        (
            ("SPEC-03", "HNSW Graph Index", "Spillover Rules"),
            ("SPEC-02", "Hot NVMe Tier", "Compaction Budgets"),
            "When HNSW Graph Index Spillover Rules evicts cold vector payloads, what background "
            "write bandwidth cap governs the referenced NVMe storage tier?",
        ),
        (
            ("SPEC-03", "Hybrid Fusion Planner", "Reranker Cascade"),
            ("SPEC-05", "Production Serving Stage", "Latency Budgets"),
            "What end-to-end interactive serving p99 millisecond SLO caps the Hybrid Fusion "
            "Planner Reranker Cascade depth?",
        ),
        (
            ("SPEC-04", "Region US-East", "Recovery Objectives"),
            ("SPEC-02", "Replication Protocol", "Failover Table"),
            "Which Raft leader election timer in the referenced replication section underlies "
            "Region US-East Recovery Objectives?",
        ),
        (
            ("SPEC-05", "Production Serving Stage", "Rollback Triggers"),
            ("SPEC-06", "Billing Ledger Exporter", "Export Backoff"),
            "When Production Serving Stage Rollback Triggers pauses metered usage export, how "
            "many idempotent flush attempts retry before alerting finance ops?",
        ),
        (
            ("SPEC-05", "Batch Scheduling", "Rollback Triggers"),
            ("SPEC-01", "Prefill Worker Pool", "Backpressure Thresholds"),
            "When overnight Batch Scheduling Rollback Triggers yields to prefill saturation, "
            "what HBM headroom floor triggers ingress 429 hints?",
        ),
        (
            ("SPEC-06", "Billing Ledger Exporter", "Sampling Rules"),
            ("SPEC-04", "Region EU-Central", "Traffic Quotas"),
            "Which Frankfurt peak QPS ceiling is enforced by Billing Ledger Exporter Sampling "
            "Rules workspace caps?",
        ),
        (
            ("SPEC-01", "Decode Worker Pool", "KV Cache Eviction Policy"),
            ("SPEC-02", "Replication Protocol", "Write Quorum"),
            "Trace the Decode Worker Pool KV Cache Eviction Policy cross-reference to determine "
            "the default and hard cap sync_quorum_replicas setting.",
        ),
    ]
    for _i, (_src_key, dst_key, q) in enumerate(cross_targets, 1):
        dst_sec = sections_by_key[dst_key]
        queries.append(
            HierarchyQuery(
                query_id=f"HB-XREF-{_i:02d}",
                category="cross_section_dependency",
                question=q,
                gold_sections=(dst_sec.breadcrumb,),
                primary_section=dst_sec.breadcrumb,
            )
        )

    return docs, queries


# ---------------------------------------------------------------------------
# Chunking strategies & structural graph index
# ---------------------------------------------------------------------------


def _section_spans_for_doc(doc: SpecDocument) -> list[tuple[int, int, str]]:
    """Map character offsets in ``doc.markdown`` to exact ground-truth ``H1 > H2 > H3``."""
    lines = doc.markdown.splitlines(keepends=True)
    spans: list[tuple[int, int, str]] = []
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line.strip())
        if m:
            lvl = len(m.group(1))
            title = m.group(2).strip()
            while headings and headings[-1][0] >= lvl:
                headings.pop()
            headings.append((lvl, title))
        sec_path = " > ".join(t for _, t in headings) if len(headings) >= 3 else ""
        spans.append((offset, offset + len(line), sec_path))
        offset += len(line)
    return spans


def _true_section_at_offset(spans: Sequence[tuple[int, int, str]], char_pos: int) -> str:
    best = ""
    for start, end, sec in spans:
        if start <= char_pos < end:
            return sec
        if start <= char_pos and sec:
            best = sec
    return best


def _extract_refs(text: str, docs_by_id: dict[str, SpecDocument]) -> tuple[str, ...]:
    refs: list[str] = []
    for match in _CROSS_REF_RE.finditer(text):
        target_doc_id = match.group(1).strip()
        target_h2 = match.group(2).strip()
        target_h3 = match.group(3).strip()
        target_doc = docs_by_id.get(target_doc_id)
        if target_doc is not None:
            refs.append(f"{target_doc.h1} > {target_h2} > {target_h3}")
    return tuple(dict.fromkeys(refs))


def _collapse_headings_to_h2(markdown: str) -> str:
    """Reproduce docling#1023: flatten all Markdown headings to level-2 ``##``."""
    return _HEADING_RE.sub(lambda m: f"## {m.group(2).strip()}", markdown)


def build_chunks_for_strategy(
    docs: Sequence[SpecDocument], strategy: StrategyName
) -> list[IndexedChunk]:
    docs_by_id = {d.doc_id: d for d in docs}
    chunks: list[IndexedChunk] = []

    for doc in docs:
        spans = _section_spans_for_doc(doc)
        if strategy == "flat_fixed_512":
            text = doc.markdown
            window = 512
            step = 448
            pos = 0
            idx = 0
            while pos < len(text):
                slice_text = text[pos : pos + window].strip()
                if slice_text:
                    mid = pos + len(slice_text) // 2
                    true_sec = _true_section_at_offset(spans, mid)
                    local_headings = [m.group(2).strip() for m in _HEADING_RE.finditer(slice_text)]
                    emitted = " > ".join(local_headings) if local_headings else ""
                    chunks.append(
                        IndexedChunk(
                            chunk_id=f"{doc.doc_id}:flat:{idx}",
                            doc_id=doc.doc_id,
                            raw_text=slice_text,
                            indexed_text=slice_text,
                            emitted_breadcrumb=emitted,
                            true_section=true_sec,
                            has_table=("| --- |" in slice_text or slice_text.count("|") >= 6),
                            outgoing_refs=(),
                        )
                    )
                    idx += 1
                if pos + window >= len(text):
                    break
                pos += step
        elif strategy == "flat_markdown_h2":
            collapsed = _collapse_headings_to_h2(doc.markdown)
            passages = chunk_document(collapsed, "text/markdown", max_chars=520)
            lines = doc.markdown.splitlines(keepends=True)
            line_offsets = [0]
            for ln in lines:
                line_offsets.append(line_offsets[-1] + len(ln))
            for idx, passage in enumerate(passages):
                start_idx = max(0, min(len(line_offsets) - 2, passage.start_line - 1))
                true_sec = _true_section_at_offset(spans, line_offsets[start_idx])
                emitted = " > ".join(passage.headings)
                chunks.append(
                    IndexedChunk(
                        chunk_id=f"{doc.doc_id}:h2:{idx}",
                        doc_id=doc.doc_id,
                        raw_text=passage.text,
                        indexed_text=passage.contextual_text,
                        emitted_breadcrumb=emitted,
                        true_section=true_sec,
                        has_table=("| --- |" in passage.text),
                        outgoing_refs=(),
                    )
                )
        else:
            # hierarchy_breadcrumb_chunks & hierarchy_plus_hybrid_graph
            passages = chunk_document(doc.markdown, "text/markdown", max_chars=520)
            for idx, passage in enumerate(passages):
                breadcrumb = " > ".join(passage.headings)
                has_table = "| --- |" in passage.text
                header_tag = f"{breadcrumb} > Table" if (breadcrumb and has_table) else breadcrumb
                indexed = f"{header_tag}\n\n{passage.text}" if header_tag else passage.text
                refs = _extract_refs(passage.text, docs_by_id)
                chunks.append(
                    IndexedChunk(
                        chunk_id=f"{doc.doc_id}:hier:{idx}",
                        doc_id=doc.doc_id,
                        raw_text=passage.text,
                        indexed_text=indexed,
                        emitted_breadcrumb=breadcrumb,
                        true_section=breadcrumb,
                        has_table=has_table,
                        outgoing_refs=refs,
                    )
                )

    return chunks


# ---------------------------------------------------------------------------
# Retrieval engines & metrics
# ---------------------------------------------------------------------------


class _Retriever:
    def __init__(self, chunks: list[IndexedChunk], strategy: StrategyName) -> None:
        self.chunks = chunks
        self.strategy = strategy
        self.embedder = HashEmbedder(dim=256)
        self.texts = [c.indexed_text for c in chunks]
        vecs = self.embedder.embed_texts(self.texts)
        self.matrix = (
            np.asarray(vecs, dtype=np.float32) if vecs else np.zeros((0, 256), dtype=np.float32)
        )
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.chunks_by_section: dict[str, list[IndexedChunk]] = defaultdict(list)
        self.section_refs: dict[str, set[str]] = defaultdict(set)
        for c in chunks:
            if c.true_section:
                self.chunks_by_section[c.true_section].append(c)
                for ref in c.outgoing_refs:
                    self.section_refs[c.true_section].add(ref)

    def retrieve(self, query: str, *, depth: int = 30) -> list[IndexedChunk]:
        qvec = np.asarray(self.embedder.embed_texts([query])[0], dtype=np.float32)
        dense_raw = self.matrix @ qvec
        dense_order = sorted(
            range(len(self.chunks)),
            key=lambda i: (-float(dense_raw[i]), self.chunks[i].chunk_id),
        )
        dense_ids = [self.chunks[i].chunk_id for i in dense_order[:depth]]

        if self.strategy == "flat_fixed_512":
            return [self.chunk_by_id[cid] for cid in dense_ids[:15]]

        bm25 = bm25_scores(query, self.texts)
        sparse_order = sorted(
            (i for i, score in enumerate(bm25) if score > 0.0),
            key=lambda i: (-bm25[i], self.chunks[i].chunk_id),
        )
        sparse_ids = [self.chunks[i].chunk_id for i in sparse_order[:depth]]
        fused = reciprocal_rank_fusion(dense_ids, sparse_ids)
        ranked_ids = sorted(fused, key=lambda cid: (-fused[cid], cid))[:depth]

        if self.strategy in {"flat_markdown_h2", "hierarchy_breadcrumb_chunks"}:
            return [self.chunk_by_id[cid] for cid in ranked_ids[:15]]

        # hierarchy_plus_hybrid_graph: late-interaction rerank + 1-hop graph traversal
        max_rrf = 2.0 / (RRF_K + 1)
        q_terms = content_terms(query)
        scored: dict[str, float] = {}
        for cid in ranked_ids:
            chunk = self.chunk_by_id[cid]
            sim, cov = interaction(query, chunk.indexed_text)
            breadcrumb_bonus = (
                0.08
                if (chunk.emitted_breadcrumb and len(chunk.emitted_breadcrumb.split(" > ")) >= 3)
                else 0.0
            )
            scored[cid] = 0.72 * sim + 0.18 * (fused[cid] / max_rrf) + 0.10 * cov + breadcrumb_bonus

        # Traverse outgoing REFERENCES_SECTION edges from top-3 seed sections using
        # complementary query-term coverage: only promote a graph-linked target above
        # its seed when the target supplies query terms that the seed itself misses.
        top_seeds = sorted(scored, key=lambda cid: (-scored[cid], cid))[:3]
        top_seed_score = scored[top_seeds[0]] if top_seeds else 0.0
        seen_seed_sections: set[str] = set()
        for rank_idx, seed_cid in enumerate(top_seeds):
            seed_chunk = self.chunk_by_id[seed_cid]
            sec = seed_chunk.true_section
            if not sec or sec in seen_seed_sections:
                continue
            seen_seed_sections.add(sec)
            targets = self.section_refs.get(sec, set())
            if not targets:
                continue
            seed_terms = content_terms(seed_chunk.indexed_text)
            uncovered = q_terms - seed_terms
            seed_decay = 1.0 / (rank_idx + 1)
            for target_sec in sorted(targets):
                target_chunks = self.chunks_by_section.get(target_sec, [])
                for t_chunk in target_chunks:
                    t_terms = content_terms(t_chunk.indexed_text)
                    t_sim, t_cov = interaction(query, t_chunk.indexed_text)
                    comp_cov = len(uncovered & t_terms) / len(uncovered) if uncovered else 0.0
                    if comp_cov >= 0.25 and len(uncovered) >= 2:
                        # Genuine cross-section bridge: target answers uncovered query terms
                        bridged = (
                            top_seed_score + (0.05 + 0.45 * comp_cov + 0.25 * t_sim) * seed_decay
                        )
                        scored[t_chunk.chunk_id] = max(scored.get(t_chunk.chunk_id, 0.0), bridged)
                    else:
                        # Supporting neighbor only — never displace a complete direct hit
                        support = min(
                            top_seed_score - 0.02,
                            scored[seed_cid] * 0.72 + 0.15 * t_sim + 0.05 * t_cov,
                        )
                        scored[t_chunk.chunk_id] = max(scored.get(t_chunk.chunk_id, 0.0), support)

        final_ids = sorted(scored, key=lambda cid: (-scored[cid], cid))[:15]
        return [self.chunk_by_id[cid] for cid in final_ids]


def _section_ranking_metrics(
    ranked_sections: Sequence[str], gold_sections: set[str]
) -> tuple[float, float, float]:
    """Compute (Recall@5, MRR@10, nDCG@10) over unique ranked section paths."""
    unique = [s for s in dict.fromkeys(ranked_sections) if s]
    top5 = unique[:5]
    top10 = unique[:10]
    recall5 = len(gold_sections.intersection(top5)) / len(gold_sections) if gold_sections else 0.0
    hits = [i for i, sec in enumerate(top10, 1) if sec in gold_sections]
    mrr10 = (1.0 / hits[0]) if hits else 0.0
    ideal_dcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold_sections), 10) + 1))
    dcg = sum(1.0 / math.log2(i + 1) for i in hits)
    ndcg10 = (dcg / ideal_dcg) if ideal_dcg > 0 else 0.0
    return recall5, mrr10, ndcg10


def _bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 2000, seed: int = 42
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        acc = 0.0
        for _ in range(n):
            acc += values[rng.randrange(n)]
        means.append(acc / n)
    means.sort()
    lo = means[max(0, math.floor(0.025 * n_resamples))]
    hi = means[min(n_resamples - 1, math.ceil(0.975 * n_resamples) - 1)]
    return round(lo, 4), round(hi, 4)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(float(ordered[lo]), 4)
    return round(float(ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)), 4)


def run_ablation(*, n_resamples: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Run the full 4-way document-hierarchy retrieval ablation and return structured metrics."""
    docs, queries = build_spec_corpus()
    results: list[StrategyMetrics] = []
    by_category: dict[str, dict[str, dict[str, float]]] = {}

    for strategy in STRATEGIES:
        chunks = build_chunks_for_strategy(docs, strategy)
        retriever = _Retriever(chunks, strategy)

        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        sec_attrs: list[float] = []
        latencies_ms: list[float] = []
        cat_buckets: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)

        for q in queries:
            t0 = perf_counter_ns()
            hits = retriever.retrieve(q.question, depth=30)
            elapsed_ms = (perf_counter_ns() - t0) / 1e6
            latencies_ms.append(elapsed_ms)

            gold = set(q.gold_sections)
            r5, mrr10, ndcg10 = _section_ranking_metrics([h.true_section for h in hits], gold)
            # Section-Attribution Acc: top-1 hits primary gold section with intact H1 > H2 > H3
            top1 = hits[0] if hits else None
            sec_attr = (
                1.0
                if (
                    top1 is not None
                    and top1.true_section == q.primary_section
                    and top1.emitted_breadcrumb == q.primary_section
                )
                else 0.0
            )
            recalls.append(r5)
            mrrs.append(mrr10)
            ndcgs.append(ndcg10)
            sec_attrs.append(sec_attr)
            cat_buckets[q.category].append((r5, mrr10, ndcg10, sec_attr))

        r5_lo, r5_hi = _bootstrap_ci(recalls, n_resamples=n_resamples, seed=seed)
        mrr_lo, mrr_hi = _bootstrap_ci(mrrs, n_resamples=n_resamples, seed=seed + 1)
        ndcg_lo, ndcg_hi = _bootstrap_ci(ndcgs, n_resamples=n_resamples, seed=seed + 2)
        sa_lo, sa_hi = _bootstrap_ci(sec_attrs, n_resamples=n_resamples, seed=seed + 3)

        results.append(
            StrategyMetrics(
                strategy=strategy,
                queries=len(queries),
                chunks_indexed=len(chunks),
                recall_at_5=round(sum(recalls) / len(recalls), 4),
                recall_at_5_ci_low=r5_lo,
                recall_at_5_ci_high=r5_hi,
                mrr_at_10=round(sum(mrrs) / len(mrrs), 4),
                mrr_at_10_ci_low=mrr_lo,
                mrr_at_10_ci_high=mrr_hi,
                ndcg_at_10=round(sum(ndcgs) / len(ndcgs), 4),
                ndcg_at_10_ci_low=ndcg_lo,
                ndcg_at_10_ci_high=ndcg_hi,
                section_attribution_acc=round(sum(sec_attrs) / len(sec_attrs), 4),
                section_attribution_ci_low=sa_lo,
                section_attribution_ci_high=sa_hi,
                median_latency_ms=_percentile(latencies_ms, 50),
                p95_latency_ms=_percentile(latencies_ms, 95),
            )
        )

        by_category[strategy] = {
            cat: {
                "queries": float(len(vals)),
                "recall_at_5": round(sum(v[0] for v in vals) / len(vals), 4),
                "mrr_at_10": round(sum(v[1] for v in vals) / len(vals), 4),
                "ndcg_at_10": round(sum(v[2] for v in vals) / len(vals), 4),
                "section_attribution_acc": round(sum(v[3] for v in vals) / len(vals), 4),
            }
            for cat, vals in sorted(cat_buckets.items())
        }

    return {
        "schema_version": "doc-hierarchy-bench/v1",
        "documents": len(docs),
        "sections": sum(len(d.sections) for d in docs),
        "queries": len(queries),
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "results": [asdict(r) for r in results],
        "by_category": by_category,
    }


def write_ablation_csv(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(StrategyMetrics.__dataclass_fields__.keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["results"]:
            writer.writerow(row)


def write_ablation_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def format_markdown_table(report: dict[str, Any]) -> str:
    lines = [
        f"### 4-Way Document Hierarchy Ablation ({report['documents']} specs, "
        f"{report['sections']} sections, {report['queries']} hierarchical queries)",
        "",
        "| Strategy | Recall@5 (95% CI) | MRR@10 (95% CI) | nDCG@10 (95% CI) | "
        "Section-Attribution Acc (95% CI) | Median Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        r5 = (
            f"{r['recall_at_5']:.4f} "
            f"[{r['recall_at_5_ci_low']:.3f}, {r['recall_at_5_ci_high']:.3f}]"
        )
        mrr = f"{r['mrr_at_10']:.4f} [{r['mrr_at_10_ci_low']:.3f}, {r['mrr_at_10_ci_high']:.3f}]"
        ndcg = (
            f"{r['ndcg_at_10']:.4f} [{r['ndcg_at_10_ci_low']:.3f}, {r['ndcg_at_10_ci_high']:.3f}]"
        )
        sa = (
            f"{r['section_attribution_acc']:.4f} "
            f"[{r['section_attribution_ci_low']:.3f}, {r['section_attribution_ci_high']:.3f}]"
        )
        lat = f"{r['median_latency_ms']:.2f} ms"
        lines.append(f"| `{r['strategy']}` | {r5} | {mrr} | {ndcg} | {sa} | {lat} |")
    return "\n".join(lines)


def render_ablation_chart(report: dict[str, Any], out_path: Path) -> None:
    """Render a dark-mode grouped bar chart with 95% bootstrap CI error bars."""
    import matplotlib  # type: ignore[import-not-found]

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    rows = report["results"]
    metrics_spec = [
        ("Recall@5", "recall_at_5", "recall_at_5_ci_low", "recall_at_5_ci_high"),
        ("MRR@10", "mrr_at_10", "mrr_at_10_ci_low", "mrr_at_10_ci_high"),
        ("nDCG@10", "ndcg_at_10", "ndcg_at_10_ci_low", "ndcg_at_10_ci_high"),
        (
            "Section\nAttribution",
            "section_attribution_acc",
            "section_attribution_ci_low",
            "section_attribution_ci_high",
        ),
    ]
    colors = {
        "flat_fixed_512": "#f85149",
        "flat_markdown_h2": "#d29922",
        "hierarchy_breadcrumb_chunks": "#58a6ff",
        "hierarchy_plus_hybrid_graph": "#3fb950",
    }
    labels = {
        "flat_fixed_512": "flat_fixed_512 (naive 512-char)",
        "flat_markdown_h2": "flat_markdown_h2 (docling#1023 H2 collapse)",
        "hierarchy_breadcrumb_chunks": "hierarchy_breadcrumb_chunks (docling#287 H1>H2>H3)",
        "hierarchy_plus_hybrid_graph": "hierarchy_plus_hybrid_graph (NexusGraph + graph)",
    }

    bg = "#0d1117"
    panel = "#161b22"
    fg = "#e6edf3"
    muted = "#8b949e"
    grid_c = "#30363d"

    fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=180)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(panel)

    x = np.arange(len(metrics_spec))
    width = 0.19

    for idx, row in enumerate(rows):
        strat = row["strategy"]
        vals = [row[key] * 100.0 for _, key, _, _ in metrics_spec]
        err_lo = [max(0.0, (row[key] - row[lo]) * 100.0) for _, key, lo, _ in metrics_spec]
        err_hi = [max(0.0, (row[hi] - row[key]) * 100.0) for _, key, _, hi in metrics_spec]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=labels.get(strat, strat),
            color=colors.get(strat, "#a371f7"),
            yerr=[err_lo, err_hi],
            capsize=3,
            error_kw={"ecolor": "#c9d1d9", "elinewidth": 1.1, "alpha": 0.85},
        )
        for bar, val, hi in zip(bars, vals, err_hi, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(109.0, val + hi + 1.8),
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                color=fg,
                fontsize=7.8,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics_spec], color=fg, fontsize=10)
    ax.set_ylabel("Score (%) with 95% Bootstrap CI", color=fg, fontsize=10)
    ax.set_ylim(0, 118)
    ax.tick_params(colors=fg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_c)
    ax.spines["bottom"].set_color(grid_c)
    ax.yaxis.grid(True, color=grid_c, linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)

    fig.suptitle(
        "NexusGraph doc-hierarchy-bench: 4-Way Retrieval Ablation "
        f"({report['queries']} hierarchical queries)",
        color=fg,
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.90,
        "6 technical specs · 54 H1 > H2 > H3 sections · multi-row tables & "
        "cross-section links · 2,000-resample bootstrap 95% CI",
        ha="center",
        color=muted,
        fontsize=8.8,
    )
    fig.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        labelcolor=fg,
        fontsize=8.8,
    )
    fig.tight_layout(rect=(0.0, 0.11, 1.0, 0.87))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=bg)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run NexusGraph 4-way document-hierarchy ablation."
    )
    parser.add_argument("--csv", type=Path, default=None, help="Output CSV path.")
    parser.add_argument("--json", type=Path, default=None, help="Output JSON path.")
    parser.add_argument(
        "--chart", type=Path, default=None, help="Optional PNG comparison chart path."
    )
    parser.add_argument("--resamples", type=int, default=2000, help="Bootstrap resample count.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic bootstrap RNG seed.")
    args = parser.parse_args(argv)

    report = run_ablation(n_resamples=args.resamples, seed=args.seed)
    if args.csv is not None:
        write_ablation_csv(report, args.csv)
    if args.json is not None:
        write_ablation_json(report, args.json)
    if args.chart is not None:
        render_ablation_chart(report, args.chart)
    print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
