# -*- coding: utf-8 -*-
"""C1 본평가 드라이버: 엔드포인트 웜업 → bench(per-entry) → e2e(집계).

classifier.classify()의 내장 재시도는 ~12초라 콜드스타트(8~9분)를 못 버틴다.
여기서 긴 재시도로 먼저 엔드포인트를 웜업한 뒤 평가를 돌린다.
판별 결과는 data/cache/<tag>.jsonl에 증분 저장되므로, bench가 중간에 실패해도
재실행하면 캐시 히트로 이어받는다(멱등).

실행: rye run python src/run_eval.py qwen [--warm-budget 1200]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import eval_bench, eval_e2e, make_classifier

PROBE = "오늘은 평범한 하루였다. 점심에 국수를 먹고 오후엔 밀린 메일을 정리했다."


def warmup(tag: str, budget_s: int = 1200, poll_s: int = 12) -> float:
    """엔드포인트가 응답할 때까지 폴링. 성공까지 걸린 초를 반환(콜드스타트 실측)."""
    clf = make_classifier(tag)
    t0 = time.monotonic()
    it = 0
    while time.monotonic() - t0 < budget_s:
        it += 1
        try:
            _, meta = clf.classify(PROBE, use_cache=False)
            dt = time.monotonic() - t0
            print(f"[{tag}] WARM (try {it}, {dt:.0f}s 경과, 판별지연 {meta['latency_s']}s)", flush=True)
            return dt
        except Exception as e:
            print(f"[{tag}] cold {time.monotonic()-t0:.0f}s: {str(e)[:90]}", flush=True)
            time.sleep(poll_s)
    raise RuntimeError(f"[{tag}] {budget_s}s 안에 웜업 실패")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--warm-budget", type=int, default=1200)
    args = ap.parse_args()

    print(f"=== [{args.tag}] 웜업 시작 ===", flush=True)
    cold_s = warmup(args.tag, budget_s=args.warm_budget)

    print(f"=== [{args.tag}] bench(560건 per-entry) 시작 ===", flush=True)
    eval_bench(args.tag)

    print(f"=== [{args.tag}] e2e(15회전 전수 집계) 시작 ===", flush=True)
    eval_e2e(args.tag)

    print(f"=== [{args.tag}] 완료 (콜드스타트 {cold_s:.0f}s) ===", flush=True)


if __name__ == "__main__":
    main()
