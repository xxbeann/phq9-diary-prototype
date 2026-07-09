# -*- coding: utf-8 -*-
"""CLI 데모: 일기 -> 문항 판별 -> 적응형 질문 생략 -> T̂ -> 중증도 + q9 플래그.

논문/스크린샷용. 판별 캐시(data/cache/<tag>.jsonl)를 쓰므로 벤치를 한 번
돌린 뒤에는 Modal 엔드포인트 없이도 동작한다(키 없이 재현).

사용:
  rye run python src/demo.py --persona P31            # 14일 시나리오(캐시)
  rye run python src/demo.py --text "오늘 새벽까지 뒤척였다..."  # 하루 즉석 판별
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from classifier import DiaryClassifier
from items import ITEMS, FIXED, Q_KEYS
from adaptive import run_day, resolve_day, coverage_stats
from convert import days_to_score, t_hat, classify_total, SEVERITY_LABELS, PROBABLE_CUT
from safety import q9_flag_period

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "bench"

MARK = {"O": "● 발현(O)", "X": "○ 양호(X)", "NA": "· 미언급"}
BAR = "─" * 58


def _clf(tag: str) -> DiaryClassifier:
    return DiaryClassifier.from_env(
        url_var=f"MODAL_ENDPOINT_URL_{tag.upper()}",
        model_var=f"MODAL_ENDPOINT_MODEL_{tag.upper()}", tag=tag)


def _print_day(text: str, labels: dict, sess) -> None:
    print(f"  일기: {text}")
    print("  판별:")
    for q in Q_KEYS:
        slot = " [슬롯]" if q in sess.slots else ""
        print(f"    {q} {ITEMS[q][0]:<7} {MARK[labels[q]]}{slot}")
    filled = [f"{q}({ITEMS[q][0]})" for q in sess.slots if q in sess.from_diary]
    asked = [f"{q}({ITEMS[q][0]})" for q in sess.questions]
    print(f"  → 일기로 채움: {', '.join(filled) or '없음'}")
    print(f"  → 질문 필요 : {', '.join(asked) or '없음(0문항)'}  (5문항 중 {sess.n_questions_saved}개 생략)")
    if sess.q9_flag:
        print("  ⚠ q9 위험 신호 감지 → 점수와 무관하게 즉시 안전 안내·전문가 연계")


def demo_single(text: str, tag: str) -> None:
    rotation = ("q4", "q9")  # 예시 회전(위험 감시 위해 q9 포함 회차)
    labels, meta = _clf(tag).classify(text)
    sess = run_day(labels, rotation)
    print(f"\n[ 당신의 하루는 — 하루 판별 데모 ]  (모델 {tag}, 회전 {rotation})")
    print(BAR)
    _print_day(text, labels, sess)
    print(BAR)


def demo_persona(pid: str, tag: str, rotation: tuple) -> None:
    diaries = {(d["persona_id"], d["day"]): d["text"]
               for d in (json.loads(l) for l in open(BENCH / "diaries.jsonl"))}
    persona = {p["persona_id"]: p for p in
               (json.loads(l) for l in open(BENCH / "personas.jsonl"))}[pid]
    specs = {(s["persona_id"], s["day"]): s for s in
             (json.loads(l) for l in open(BENCH / "specs.jsonl"))}
    clf = _clf(tag)

    day_labels, sessions, finals = [], [], []
    for d in range(14):
        labels, _ = clf.classify(diaries[(pid, d)])  # 캐시 히트
        day_labels.append(labels)
        sess = run_day(labels, rotation)
        finals.append(resolve_day(sess, specs[(pid, d)]["symptoms"]))
        sessions.append(sess)

    print(f"\n[ 당신의 하루는 — 14일 적응형 시나리오 ]  (페르소나 {pid}·{persona['role']}, 모델 {tag}, 회전 {rotation})")
    print(BAR)
    # 대표 하루 = q9 신호가 잡힌 날(있으면), 없으면 슬롯이 가장 많이 채워진 날
    q9_days = [d for d in range(14) if sessions[d].q9_flag]
    show = q9_days[0] if q9_days else max(range(14), key=lambda d: sessions[d].n_questions_saved)
    print(f"■ {show}일차 상세" + ("  (q9 위험 신호 발생일)" if show in q9_days else ""))
    _print_day(diaries[(pid, show)], day_labels[show], sessions[show])
    print(BAR)

    # 14일 집계 -> T̂ -> 중증도
    slots = list(FIXED) + list(rotation)
    scores = {q: days_to_score(sum(1 for f in finals if f[q])) for q in slots}
    est = t_hat(sum(scores.values()))
    lvl = classify_total(est)
    cov = coverage_stats(sessions)
    saved = 5 - cov["avg_questions_per_day"]

    print("■ 14일 집계 결과")
    print("  슬롯 문항 점수(발현일→0~3): " +
          ", ".join(f"{q} {scores[q]}" for q in slots))
    print(f"  추정 총점 T̂ = 9·({sum(scores.values())})/5 = {est:.1f} / 27")
    print(f"  중증도 판정 : {SEVERITY_LABELS[lvl]}"
          f"  (우울 의심 {'예' if est >= PROBABLE_CUT else '아니오'}, 컷 ≥{PROBABLE_CUT})")
    print(f"  질문 절감   : 하루 평균 {cov['avg_questions_per_day']:.2f}문항 질문 "
          f"(5문항 중 {saved:.2f}개 일기로 대체)")
    print(f"  q9 상시감시 : {'⚠ 위험 신호 있었음 → 안전 경로 트리거' if q9_flag_period(day_labels) else '신호 없음'}")
    print(BAR)
    # 참고: 실제 GT
    print(f"  (참고 GT) 실제 총점 {persona['total']}·{persona['severity_label']}, q9 점수 {persona['scores']['q9']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", help="예: P31 (14일 캐시 시나리오)")
    ap.add_argument("--text", help="하루 일기 즉석 판별")
    ap.add_argument("--tag", default="qwen")
    ap.add_argument("--rotation", default="q4,q9", help="랜덤 2문항, 예: q4,q9")
    args = ap.parse_args()
    rot = tuple(args.rotation.split(","))

    if args.text:
        demo_single(args.text, args.tag)
    else:
        demo_persona(args.persona or "P31", args.tag, rot)


if __name__ == "__main__":
    main()
