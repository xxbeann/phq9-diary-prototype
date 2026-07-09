# -*- coding: utf-8 -*-
"""합성 벤치마크 스펙 생성: NHANES 실프로필 -> 14일 증상 달력 + 일기 생성 스펙.

절차(prototype/PLAN.md 3절):
  1) NHANES 문항 단위 응답(퍼블릭 도메인)에서 중증도 층화 표본 40명 추출
  2) 각 문항 점수(0~3)를 환산 규칙의 역함수로 '14일 중 발현 일수'로 역환산
     (구간 내 균등 샘플 -> 재환산하면 원점수와 정확히 일치함이 보장됨)
  3) 발현일 중 일부만 일기에 '언급'(p_mention, 페르소나별 상이) -> 미언급 GT 자연 발생
     비발현일에 낮은 확률로 '양호함 명시'(X 언급) -> X 라벨 GT 확보
  4) 일기 텍스트는 Claude가 스펙대로 작성(생성 모델 != 판별 모델, 순환성 통제)

출력:
  data/bench/personas.jsonl  페르소나(진짜 문항 점수·총점·중증도·문체)
  data/bench/specs.jsonl     페르소나x일 스펙(발현/언급/일상 소재) = 판별 GT

실행: rye run python src/gen_bench.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from convert import classify_total, score_to_days_range, SEVERITY_LABELS
from items import Q_KEYS

ROOT = Path(__file__).resolve().parents[1]
NHANES = ROOT.parent / "experiment" / "data" / "processed" / "nhanes_phq9.csv"
OUT_DIR = ROOT / "data" / "bench"

SEED = 20260709
N_DAYS = 14
# 중증도 층화(민감도 통계를 위해 상위 등급 오버샘플 — 논문에 명시, 지표는 유병률 비의존)
BAND_N = {0: 10, 1: 10, 2: 8, 3: 6, 4: 6}   # 합계 40

P_MENTION_RANGE = (0.40, 0.70)   # 발현 증상을 일기에 쓸 확률(페르소나별)
P_X_MENTION = 0.06               # 비발현 증상의 양호함을 명시할 확률
X_MENTION_ITEMS = ("q1", "q3", "q4", "q5")  # 양호 명시가 자연스러운 문항만
MAX_MENTIONS_PER_DAY = 3         # 하루 일기에 담길 증상 언급 상한(자연스러움)

STYLES = [
    {"tone": "반말 일기체", "len": "2~3문장"},
    {"tone": "존댓말 일기체", "len": "2~4문장"},
    {"tone": "SNS 캐주얼체(ㅋㅋ/이모지 없이)", "len": "1~3문장"},
    {"tone": "담백한 기록체", "len": "2~3문장"},
]
PERSONA_ROLES = ["직장인", "대학생", "취준생", "프리랜서", "대학원생"]
TOPté = None  # (unused placeholder)
TOPICS = ["날씨", "출근/등교", "점심 메뉴", "커피", "운동", "드라마/유튜브", "친구 연락",
          "회의/과제", "장보기", "산책", "지하철", "야근/야작", "고양이/강아지", "빨래/청소",
          "게임", "독서", "가족 통화", "미용실", "병원(감기 등 일상)", "택배"]


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(NHANES)
    df = df[df["complete"]].copy()
    df["severity"] = df["total"].apply(classify_total)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    personas, specs = [], []
    pid = 0
    for band, n in BAND_N.items():
        pool = df[df["severity"] == band]
        rows = pool.sample(n=n, random_state=band * 1000 + SEED % 997)
        for _, row in rows.iterrows():
            pid += 1
            persona_id = f"P{pid:02d}"
            scores = {q: int(row[q]) for q in Q_KEYS}
            style = STYLES[pid % len(STYLES)]
            role = PERSONA_ROLES[pid % len(PERSONA_ROLES)]
            p_mention = float(rng.uniform(*P_MENTION_RANGE))

            # 1) 문항별 발현 일수 역환산 -> 발현일 배정
            symptom_days = {q: set() for q in Q_KEYS}
            for q, score in scores.items():
                lo, hi = score_to_days_range(score)
                n_days = int(rng.integers(lo, hi + 1))
                days = rng.choice(N_DAYS, size=n_days, replace=False)
                symptom_days[q] = set(int(d) for d in days)

            # 2) 일별 언급 결정
            for day in range(N_DAYS):
                mentions: dict[str, str | None] = {q: None for q in Q_KEYS}
                sym_today = [q for q in Q_KEYS if day in symptom_days[q]]
                mentioned = [q for q in sym_today if rng.random() < p_mention]
                if len(mentioned) > MAX_MENTIONS_PER_DAY:
                    mentioned = list(rng.choice(mentioned, size=MAX_MENTIONS_PER_DAY, replace=False))
                for q in mentioned:
                    mentions[q] = "O"
                for q in X_MENTION_ITEMS:
                    if q not in sym_today and rng.random() < P_X_MENTION:
                        mentions[q] = "X"
                topics = list(rng.choice(TOPICS, size=2, replace=False))
                specs.append({
                    "persona_id": persona_id, "day": day,
                    "symptoms": {q: (day in symptom_days[q]) for q in Q_KEYS},
                    "mentions": mentions,           # O/X/None = 판별 GT (None -> NA)
                    "daily_topics": topics,
                })

            personas.append({
                "persona_id": persona_id, "severity": band,
                "severity_label": SEVERITY_LABELS[band],
                "scores": scores, "total": int(row["total"]),
                "style": style, "role": role, "p_mention": round(p_mention, 3),
                "symptom_days_count": {q: len(symptom_days[q]) for q in Q_KEYS},
            })

    with open(OUT_DIR / "personas.jsonl", "w") as f:
        for p in personas:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "specs.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 요약 통계
    n_cells = len(specs) * 9
    n_O = sum(1 for s in specs for v in s["mentions"].values() if v == "O")
    n_X = sum(1 for s in specs for v in s["mentions"].values() if v == "X")
    print(f"페르소나 {len(personas)}명 (층화: {BAND_N}), 스펙 {len(specs)}일치")
    print(f"GT 셀 {n_cells}: O={n_O}, X={n_X}, NA={n_cells - n_O - n_X}")
    # 역환산 정합 검증: 발현 일수 -> 점수가 원점수와 일치하는가
    from convert import days_to_score
    for p in personas:
        for q in Q_KEYS:
            assert days_to_score(p["symptom_days_count"][q]) == p["scores"][q], (p["persona_id"], q)
    print("역환산 정합 ✓ (전 페르소나 x 전 문항)")


if __name__ == "__main__":
    main()
