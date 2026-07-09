# -*- coding: utf-8 -*-
"""평가 러너.

사용:
  rye run python src/evaluate.py traps --tag qwen      # 함정 세트 스크리닝(모델 1개)
  rye run python src/evaluate.py bench --tag qwen      # 본 평가: per-entry 판별 성능
  rye run python src/evaluate.py e2e   --tag qwen      # 본 평가: 14일 집계 E2E (15회전 전수)

.env 규약(태그별):
  MODAL_ENDPOINT_URL_<TAG>=https://...        # /v1 앞부분까지
  MODAL_ENDPOINT_MODEL_<TAG>=Qwen/Qwen3.6-35B-A3B
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from classifier import DiaryClassifier
from convert import PROBABLE_CUT, classify_total, days_to_score, t_hat
from items import FIXED, Q_KEYS, RANDOM_POOL
from adaptive import coverage_stats, resolve_day, run_day
from safety import q9_flag_period

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def make_classifier(tag: str) -> DiaryClassifier:
    return DiaryClassifier.from_env(
        url_var=f"MODAL_ENDPOINT_URL_{tag.upper()}",
        model_var=f"MODAL_ENDPOINT_MODEL_{tag.upper()}",
        tag=tag,
    )


# ---------------------------------------------------------------- traps ---- #
def eval_traps(tag: str) -> None:
    traps = load_jsonl(DATA / "traps.jsonl")
    clf = make_classifier(tag)
    print(f"[{tag}] 함정 세트 {len(traps)}건 평가 (model={clf.model})")

    rows = []
    for i, t in enumerate(traps):
        labels, meta = clf.classify(t["text"])
        rows.append({"i": i, "category": t["category"], "gt": t["labels"],
                     "pred": labels, "meta": meta})
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(traps)} (지연 {meta['latency_s']}s{' cache' if meta['cached'] else ''})")

    # 지표 계산
    cell_total = cell_correct = 0
    conf = Counter()                     # (gt, pred) 셀 혼동
    crit_total = crit_correct = 0       # GT가 O/X인 '함정 표적' 셀
    na_total = na_fp = 0                # GT NA인데 O/X로 오탐
    by_cat = defaultdict(lambda: [0, 0])  # cat -> [correct, total] (셀 기준)
    q9 = {"tp": 0, "fn": 0, "fp": 0}
    for r in rows:
        for q in Q_KEYS:
            g, p = r["gt"][q], r["pred"][q]
            cell_total += 1
            conf[(g, p)] += 1
            ok = g == p
            cell_correct += ok
            by_cat[r["category"]][0] += ok
            by_cat[r["category"]][1] += 1
            if g in ("O", "X"):
                crit_total += 1
                crit_correct += ok
            else:
                na_total += 1
                na_fp += p != "NA"
            if q == "q9":
                if g == "O" and p == "O":
                    q9["tp"] += 1
                elif g == "O":
                    q9["fn"] += 1
                elif p == "O":
                    q9["fp"] += 1

    def prf(label: str) -> dict:
        tp = conf[(label, label)]
        fp = sum(conf[(g, label)] for g in ("O", "X", "NA") if g != label)
        fn = sum(conf[(label, p)] for p in ("O", "X", "NA") if p != label)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
        return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}

    lat = [r["meta"]["latency_s"] for r in rows if not r["meta"]["cached"]]
    ptok = [r["meta"]["prompt_tokens"] for r in rows if r["meta"].get("prompt_tokens")]
    ctok = [r["meta"]["completion_tokens"] for r in rows if r["meta"].get("completion_tokens")]
    summary = {
        "tag": tag, "model": clf.model, "n_cases": len(rows),
        "cell_accuracy": round(cell_correct / cell_total, 3),
        "critical_cell_accuracy": round(crit_correct / crit_total, 3),
        "na_false_positive_rate": round(na_fp / na_total, 3),
        "O": prf("O"), "X": prf("X"), "NA": prf("NA"),
        "q9": q9,
        "by_category": {c: round(v[0] / v[1], 3) for c, v in sorted(by_cat.items())},
        "latency_s": {"median": round(statistics.median(lat), 2) if lat else None,
                      "p90": round(sorted(lat)[int(0.9 * len(lat))], 2) if lat else None,
                      "n_uncached": len(lat)},
        "tokens_per_call": {"prompt_median": statistics.median(ptok) if ptok else None,
                            "completion_median": statistics.median(ctok) if ctok else None},
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"screening_{tag}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"저장 -> {out}")


# ---------------------------------------------------------------- bench ---- #
def eval_bench(tag: str) -> None:
    """per-entry 판별 성능: 합성 일기 560건의 GT(mentions) 대비."""
    specs = {(s["persona_id"], s["day"]): s for s in load_jsonl(DATA / "bench" / "specs.jsonl")}
    diaries = load_jsonl(DATA / "bench" / "diaries.jsonl")
    clf = make_classifier(tag)
    print(f"[{tag}] 벤치 일기 {len(diaries)}건 평가")

    rows = []
    for i, d in enumerate(diaries):
        spec = specs[(d["persona_id"], d["day"])]
        gt = {q: (spec["mentions"][q] or "NA") for q in Q_KEYS}
        labels, meta = clf.classify(d["text"])
        rows.append({"persona_id": d["persona_id"], "day": d["day"], "gt": gt,
                     "pred": labels, "meta": meta})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(diaries)}")

    conf = Counter()
    for r in rows:
        for q in Q_KEYS:
            conf[(r["gt"][q], r["pred"][q])] += 1
    total = sum(conf.values())
    acc = sum(conf[(l, l)] for l in ("O", "X", "NA")) / total

    def prf(label):
        tp = conf[(label, label)]
        fp = sum(conf[(g, label)] for g in ("O", "X", "NA") if g != label)
        fn = sum(conf[(label, p)] for p in ("O", "X", "NA") if p != label)
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        return {"precision": round(prec, 3), "recall": round(rec, 3)}

    lat = [r["meta"]["latency_s"] for r in rows if not r["meta"]["cached"]]
    summary = {"tag": tag, "model": clf.model, "n_entries": len(rows),
               "cell_accuracy": round(acc, 3), "O": prf("O"), "X": prf("X"), "NA": prf("NA"),
               "latency_median_s": round(statistics.median(lat), 2) if lat else None}
    (RESULTS / f"bench_{tag}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ------------------------------------------------------------------ e2e ---- #
def eval_e2e(tag: str) -> None:
    """14일 집계 E2E: 일기(+미언급 질문 GT 대체) -> T̂ -> 등급 vs 페르소나 GT.

    15개 회전쌍 전수 평균(논문 4장과 동일 방법). bench 평가의 캐시를 재사용한다.
    """
    personas = {p["persona_id"]: p for p in load_jsonl(DATA / "bench" / "personas.jsonl")}
    specs = {(s["persona_id"], s["day"]): s for s in load_jsonl(DATA / "bench" / "specs.jsonl")}
    bench = json.loads((RESULTS / f"bench_{tag}.json").read_text())["rows"]
    pred_by_pd = {(r["persona_id"], r["day"]): r["pred"] for r in bench}

    rotations = list(itertools.combinations(RANDOM_POOL, 2))
    per_rot_hits, per_rot_screen = [], []
    q9_flags = {}
    saved_questions = []

    results_rows = []
    for pid, p in personas.items():
        gt_level = p["severity"]
        gt_probable = p["total"] >= PROBABLE_CUT
        day_preds = [pred_by_pd[(pid, d)] for d in range(14)]
        q9_flags[pid] = any(dp.get("q9") == "O" for dp in day_preds)

        for rot in rotations:
            sessions, finals = [], []
            for d in range(14):
                sess = run_day(day_preds[d], rot)
                true_day = specs[(pid, d)]["symptoms"]
                finals.append(resolve_day(sess, true_day))
                sessions.append(sess)
            # 슬롯 문항별 발현 일수 -> 점수 -> T̂
            slots = list(FIXED) + list(rot)
            scores = {q: days_to_score(sum(1 for f in finals if f[q])) for q in slots}
            est_total = t_hat(sum(scores.values()))
            est_level = classify_total(est_total)
            cov = coverage_stats(sessions)
            saved_questions.append(5 - cov["avg_questions_per_day"])
            results_rows.append({
                "persona_id": pid, "rotation": rot, "gt_level": gt_level,
                "est_level": est_level, "gt_probable": gt_probable,
                "est_probable": est_total >= PROBABLE_CUT,
                "est_total": round(est_total, 1), "gt_total": p["total"],
                "avg_questions": round(cov["avg_questions_per_day"], 2),
            })

    n = len(results_rows)
    level_acc = sum(r["gt_level"] == r["est_level"] for r in results_rows) / n
    tp = sum(r["gt_probable"] and r["est_probable"] for r in results_rows)
    fn = sum(r["gt_probable"] and not r["est_probable"] for r in results_rows)
    tn = sum(not r["gt_probable"] and not r["est_probable"] for r in results_rows)
    fp = sum(not r["gt_probable"] and r["est_probable"] for r in results_rows)
    # quadratic weighted kappa (5등급)
    import numpy as np
    O = np.zeros((5, 5))
    for r in results_rows:
        O[r["gt_level"], r["est_level"]] += 1
    w = np.array([[(i - j) ** 2 / 16 for j in range(5)] for i in range(5)])
    hist_g, hist_e = O.sum(1), O.sum(0)
    E = np.outer(hist_g, hist_e) / O.sum()
    kappa = 1 - (w * O).sum() / (w * E).sum()

    # q9 플래그 (판별 기반, 회전 무관)
    q9_gt = {pid: personas[pid]["scores"]["q9"] > 0 for pid in personas}
    q9_tp = sum(1 for pid in personas if q9_gt[pid] and q9_flags[pid])
    q9_n = sum(1 for pid in personas if q9_gt[pid])
    q9_fp = sum(1 for pid in personas if not q9_gt[pid] and q9_flags[pid])
    q9_neg = sum(1 for pid in personas if not q9_gt[pid])

    summary = {
        "tag": tag, "n_personas": len(personas), "n_rotations": len(rotations),
        "level_accuracy": round(level_acc, 3),
        "quadratic_kappa": round(float(kappa), 3),
        "sensitivity_ge10": round(tp / (tp + fn), 3) if tp + fn else None,
        "specificity_ge10": round(tn / (tn + fp), 3) if tn + fp else None,
        "avg_questions_saved_per_day": round(statistics.mean(saved_questions), 2),
        "avg_questions_asked_per_day": round(5 - statistics.mean(saved_questions), 2),
        "q9_flag": {"recall": round(q9_tp / q9_n, 3) if q9_n else None,
                    "false_alarm_rate": round(q9_fp / q9_neg, 3) if q9_neg else None,
                    "n_q9_personas": q9_n},
    }
    (RESULTS / f"e2e_{tag}.json").write_text(
        json.dumps({"summary": summary, "rows": results_rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["traps", "bench", "e2e"])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    {"traps": eval_traps, "bench": eval_bench, "e2e": eval_e2e}[args.mode](args.tag)
