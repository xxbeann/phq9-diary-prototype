# -*- coding: utf-8 -*-
"""C1 본평가 결과 -> 논문 §4.2.6 그림 3종.

논문 기존 그림(4-1~4-4)과 동일 스타일: AppleGothic, 팔레트 #8f83ed/#e07a5f/#3d9a74,
dpi 150. 차트 축·제목은 그림 4 계열과 맞춰 영어(v23 결정: 차트 제목 영어 유지).
데이터 출처: results/c1_summary.json (원시 rows에서 산출·교차검증됨).

실행: rye run python src/plot_c2.py
산출: results/figures/{perf_comparison,cost_latency,question_savings}.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

C_QWEN, C_GEMMA, C_ACCENT = "#8f83ed", "#e07a5f", "#3d9a74"

S = json.load(open(ROOT / "results" / "c1_summary.json"))["models"]
Q, G = S["qwen"], S["gemma"]


def fig_perf() -> None:
    """정확도 계열 6지표 그룹 막대(qwen vs gemma) — '4B가 35B에 필적'."""
    metrics = [("cell-acc", "bench_cell"), ("O-recall", "O_rec"), ("kappa", "kappa"),
               ("sens>=10", "sens"), ("spec>=10", "spec"), ("q9-recall", "q9_recall")]
    labels = [m[0] for m in metrics]
    qv = [Q[m[1]] for m in metrics]
    gv = [G[m[1]] for m in metrics]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - w / 2, qv, w, label="Qwen3.6-35B-A3B", color=C_QWEN)
    b2 = ax.bar(x + w / 2, gv, w, label="Gemma-4-E4B", color=C_GEMMA)
    for b in (b1, b2):
        ax.bar_label(b, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08); ax.set_ylabel("score")
    ax.set_title("Diary classifier: model comparison (key metrics)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGS / "perf_comparison.png", dpi=150); plt.close(fig)


def fig_cost_latency() -> None:
    """지연(p50/p90) + 콜드스타트 — 컴공적 성능 축. qwen이 4배 빠름(MoE)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    models = ["Qwen3.6\n35B-A3B", "Gemma-4\nE4B"]
    x = np.arange(2); w = 0.35
    p50 = [Q["lat_p50"], G["lat_p50"]]
    p90 = [Q["lat_p90"], G["lat_p90"]]
    b1 = ax1.bar(x - w / 2, p50, w, label="median", color=C_QWEN)
    b2 = ax1.bar(x + w / 2, p90, w, label="p90", color=C_GEMMA)
    for b in (b1, b2):
        ax1.bar_label(b, fmt="%.2fs", fontsize=8, padding=2)
    ax1.set_xticks(x); ax1.set_xticklabels(models)
    ax1.set_ylabel("per-diary latency (s, warm)")
    ax1.set_title("Inference latency"); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.25)
    cold = [Q["cold_start_s"], G["cold_start_s"]]
    b3 = ax2.bar(x, cold, 0.5, color=C_ACCENT)
    ax2.bar_label(b3, fmt="%ds", fontsize=8, padding=2)
    ax2.set_xticks(x); ax2.set_xticklabels(models)
    ax2.set_ylabel("cold start (s, scale-to-zero)")
    ax2.set_title("Cold start"); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGS / "cost_latency.png", dpi=150); plt.close(fig)


def fig_question_savings() -> None:
    """9 -> 5(하이브리드) -> 실제 질문(일기 후) 절감 퍼널."""
    stages = ["Full PHQ-9", "Hybrid\n(fixed 3 + 2)", f"After diary\n(qwen {Q['q_asked']:.2f})",
              f"After diary\n(gemma {G['q_asked']:.2f})"]
    vals = [9, 5, Q["q_asked"], G["q_asked"]]
    colors = ["#b9b3c9", C_ACCENT, C_QWEN, C_GEMMA]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b = ax.bar(np.arange(len(vals)), vals, 0.6, color=colors)
    ax.bar_label(b, fmt="%.2f", fontsize=9, padding=2)
    ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(stages, fontsize=9)
    ax.set_ylabel("questions asked per day")
    ax.set_ylim(0, 10)
    ax.set_title("Adaptive question reduction (diary fills slots)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIGS / "question_savings.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_perf()
    fig_cost_latency()
    fig_question_savings()
    print("saved:", ", ".join(p.name for p in sorted(FIGS.glob("*.png"))))
