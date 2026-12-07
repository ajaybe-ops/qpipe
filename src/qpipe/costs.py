"""Bottom-up cost model for both stages, effective-token cost and break-even.

All prices are explicit inputs (config/costs.yaml) so the model can be re-run for
a different cloud or a reserved/committed-spend discount. Nothing is hard-coded
into the conclusions: the numbers in the memo are outputs of this module.

Units: TB = 1000 GB (cloud billing convention), PB = 1000 TB, tokens are LLM
tokens (~4 bytes of English web text, 3.2 bytes of code).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Prices:
    # compute
    node_usd_hr: float = 0.80          # 64 vCPU spot, us-east-1 class
    node_vcpu: int = 64
    gpu_usd_hr: float = 1.20           # A100-80GB spot
    gpu_peak_flops: float = 312e12     # bf16 dense
    gpu_mfu: float = 0.40
    sandbox_usd_vcpu_hr: float = 0.04
    # storage (per TB-month)
    s3_std_usd_tb_month: float = 23.0
    s3_ia_usd_tb_month: float = 12.5
    glacier_usd_tb_month: float = 1.0
    storage_months: float = 2.0
    # tokens
    bytes_per_token: float = 4.0
    teacher_usd_per_mtok_out: float = 3.00
    judge_usd_per_mtok_in: float = 0.15
    judge_usd_per_mtok_out: float = 0.60
    rm_usd_per_mtok: float = 0.20
    # pipeline engineering
    eng_usd_day: float = 900.0


def load_prices(path: str | None = None) -> Prices:
    """Load a YAML price sheet over the defaults (config-as-code for economics)."""
    if path is None:
        return Prices()
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        user = yaml.safe_load(fh) or {}
    if not isinstance(user, dict):
        raise ValueError("cost config root must be a mapping")
    known = set(Prices.__dataclass_fields__)
    unknown = set(user) - known
    if unknown:
        raise ValueError(f"unknown price keys: {sorted(unknown)}")
    base = Prices()
    for k, v in list(user.items()):
        # YAML 1.1 treats "3.12e14" as a string (no exponent sign). Coerce to the
        # declared field type so a price sheet cannot silently become a string.
        if isinstance(v, str):
            target = type(getattr(base, k))
            user[k] = float(v) if target is float else int(v)
    return Prices(**{**{k: getattr(base, k) for k in known}, **user})


@dataclass
class Stage1Model:
    measured_mb_s_core: float = 4.0
    kernel_gain_vs_python: float = 6.0   # Rust/C++ shingle+hash kernels vs this repo
    io_cap_mb_s_node: float = 200.0      # S3 GET ceiling per 64-vCPU node
    passes_overhead: float = 2.5         # sign pass, sort pass, join/output pass
    node_utilization: float = 0.85
    retry_overhead: float = 1.15

    def node_throughput_mb_s(self, prices: Prices) -> float:
        cpu = self.measured_mb_s_core * self.kernel_gain_vs_python * prices.node_vcpu
        effective = min(cpu, self.io_cap_mb_s_node)
        return effective / self.passes_overhead * self.node_utilization

    def usd_per_tb(self, prices: Prices) -> float:
        tp = self.node_throughput_mb_s(prices)  # MB/s
        tb_per_node_hr = tp * 3600 / 1e6
        node_hr_per_tb = 1.0 / tb_per_node_hr
        return node_hr_per_tb * prices.node_usd_hr * self.retry_overhead


@dataclass
class Stage2Rates:
    """Per-trace costs in USD, derived from measured/estimated work units."""
    heuristic_usd_per_trace: float = 2e-7      # 1 ms CPU
    dedup_usd_per_trace: float = 4e-7          # 2 ms CPU + signature I/O
    consistency_usd_per_trace: float = 0.0     # samples already generated; comparison is free
    execution_usd_per_trace: float = 2.4e-5    # 2 CPU-s at $0.04/vCPU-hr
    math_usd_per_trace: float = 1e-6
    rm_usd_per_trace: float = 1.5e-4           # 750 tokens * $0.20/M
    judge_tokens_in: int = 1300
    judge_tokens_out: int = 120
    judge_calls_per_trace: int = 1              # 2 with position swap on a sample
    generation_tokens_out: int = 900


def stage2_unit_costs(p: Prices, r: Stage2Rates | None = None) -> dict[str, float]:
    r = r or Stage2Rates()
    judge = r.judge_calls_per_trace * (
        r.judge_tokens_in / 1e6 * p.judge_usd_per_mtok_in
        + r.judge_tokens_out / 1e6 * p.judge_usd_per_mtok_out
    )
    gen = r.generation_tokens_out / 1e6 * p.teacher_usd_per_mtok_out
    return {
        "generation": gen,
        "heuristic": r.heuristic_usd_per_trace,
        "dedup": r.dedup_usd_per_trace,
        "consistency": r.consistency_usd_per_trace,
        "execution": r.execution_usd_per_trace,
        "math": r.math_usd_per_trace,
        "reward_model": r.rm_usd_per_trace,
        "judge": judge,
    }


def stage1_economics(
    prices: Prices, model: Stage1Model, tb: float = 1000.0, storage_tier: str = "ia"
) -> dict[str, Any]:
    tp = model.node_throughput_mb_s(prices)
    usd_tb = model.usd_per_tb(prices)
    hours = tb / (tp * 3600 / 1e6)
    store_rate = {
        "std": prices.s3_std_usd_tb_month,
        "ia": prices.s3_ia_usd_tb_month,
        "glacier": prices.glacier_usd_tb_month,
    }[storage_tier]
    storage = tb * store_rate * prices.storage_months
    # Apply the same retry overhead as usd_per_tb, otherwise the per-TB rate and
    # the whole-corpus compute line disagree by 15% and a reader cannot reconcile them.
    compute = hours * prices.node_usd_hr * model.retry_overhead
    return {
        "node_mb_s": tp,
        "tb_per_node_hr": tp * 3600 / 1e6,
        "node_hours": hours,
        "compute_usd": compute,
        "usd_per_tb": usd_tb,
        "storage_usd": storage,
        "storage_usd_per_tb_month": store_rate,
        "total_usd": compute + storage,
        "total_per_tb": (compute + storage) / tb,
    }


def train_usd_per_mtok(params: float, p: Prices) -> float:
    flops_per_token = 6.0 * params
    tokens_per_s = p.gpu_peak_flops * p.gpu_mfu / flops_per_token
    usd_per_token = p.gpu_usd_hr / 3600 / tokens_per_s
    return usd_per_token * 1e6


def effective_token_cost(
    prices: Prices,
    stage1: Stage1Model,
    s2_costs: dict[str, float],
    params: float = 7e9,
    bytes_per_token: float | None = None,
    tokens_per_trace: int = 700,
    stage1_share_of_bytes: float = 0.75,
    s2_cost_per_kept_trace: float | None = None,
) -> dict[str, float]:
    """USD per million tokens that survive both stages and reach the trainer.

    `s2_cost_per_kept_trace` overrides the verification-only figure in
    `s2_costs`. Pass the all-in cost (generation + verification, divided by
    accepted traces) to answer the question that actually matters: what does one
    accepted token cost when you also paid to generate the rejects?
    """
    bpt = bytes_per_token or prices.bytes_per_token
    tb_per_mtok = 1e6 * bpt / 1e12
    s1 = stage1.usd_per_tb(prices) * tb_per_mtok / stage1_share_of_bytes
    s2_kept = (
        s2_cost_per_kept_trace
        if s2_cost_per_kept_trace is not None
        else s2_costs["_cost_per_kept_trace"]
    )
    s2 = s2_kept / tokens_per_trace * 1e6  # USD per trace / tokens per trace -> USD/M tokens
    train = train_usd_per_mtok(params, prices)
    return {
        "stage1_usd_per_mtok": s1,
        "stage2_usd_per_mtok": s2,
        "train_usd_per_mtok": train,
        "total_usd_per_mtok": s1 + s2 + train,
        "pipeline_share": (s1 + s2) / (s1 + s2 + train),
    }


def breakeven_penalty(pipeline_usd_per_mtok: float, train_usd_per_mtok: float) -> float:
    """Required fractional token saving from training on clean data to break even.

    clean cost per effective token = pipeline + train
    dirty cost per effective token = train / (1 + penalty) * ... derivation:
        dirtied: to reach the same loss you need (1+p) tokens, each at train cost t
        clean:   pipeline c + train cost t per token
        break even: (1+p) * t = c + t  ->  p* = c / t
    """
    return pipeline_usd_per_mtok / train_usd_per_mtok


def break_even_table(
    prices: Prices, stage1: Stage1Model, s2_costs: dict[str, float], params_list=(1e9, 7e9, 70e9)
) -> list[dict[str, float]]:
    rows = []
    for params in params_list:
        e = effective_token_cost(prices, stage1, s2_costs, params=params)
        p_star = breakeven_penalty(
            e["stage1_usd_per_mtok"] + e["stage2_usd_per_mtok"], e["train_usd_per_mtok"]
        )
        rows.append({"params": params, **e, "breakeven_token_penalty": p_star})
    return rows


def fmt_usd(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    if x >= 0.01:
        return f"${x:.3f}"
    return f"${x:.2e}"


def markdown_table(rows: list[dict[str, Any]], cols: list[tuple[str, str, str]]) -> str:
    """cols: (key, header, fmt) where fmt is one of usd, int, f2, f3, pct, sci."""
    def cell(v: Any, fmt: str) -> str:
        if v is None:
            return "-"
        if fmt == "usd":
            return fmt_usd(float(v))
        if fmt == "int":
            return f"{int(v):,}"
        if fmt == "f2":
            return f"{float(v):.2f}"
        if fmt == "f3":
            return f"{float(v):.3f}"
        if fmt == "pct":
            return f"{100 * float(v):.1f}%"
        if fmt == "sci":
            return f"{float(v):.2e}"
        if fmt == "f1":
            return f"{float(v):.1f}"
        return str(v)

    head = "| " + " | ".join(h for _, h, _ in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = ["| " + " | ".join(cell(r.get(k), f) for k, _, f in cols) + " |" for r in rows]
    return "\n".join([head, sep, *body])
