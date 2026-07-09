# -*- coding: utf-8 -*-
"""적응형 세션 로직: 일기가 채운 문항은 질문을 생략하고, 미언급 문항만 질문한다.

하루의 흐름(논문 3.3절 확장):
  1) 해당 회차의 문항 슬롯 = 고정 3(q1,q2,q3) + 랜덤 2(회전쌍)
  2) 그날 일기를 판별기(classifier)에 통과 -> q1..q9 각 O/X/NA
  3) 슬롯 문항 중 판별이 O 또는 X인 것은 일기로 채움(질문 생략)
     판별이 NA(미언급)인 것만 사용자에게 O/X 질문
  4) q9는 슬롯과 무관하게 O 감지 시 안전 플래그(safety.py)

E2E 시뮬레이션에서는 '사용자가 질문에 답했다'를 그날의 실제 증상값(GT)으로
대체하여, 일기+질문 결합 경로의 최종 판정 정확도를 평가한다.
"""
from dataclasses import dataclass, field

from items import FIXED, Q_KEYS


@dataclass
class DaySession:
    """하루치 적응형 세션 결과."""
    rotation: tuple            # 그날의 랜덤 2문항 (예: ("q5", "q8"))
    from_diary: dict = field(default_factory=dict)   # 일기로 채워진 슬롯 {q: True/False} (O->True, X->False)
    questions: list = field(default_factory=list)    # 질문해야 하는 슬롯 문항 목록
    q9_flag: bool = False

    @property
    def slots(self) -> tuple:
        return tuple(FIXED) + tuple(self.rotation)

    @property
    def n_questions_saved(self) -> int:
        return len(self.slots) - len(self.questions)


def run_day(diary_labels: dict, rotation: tuple) -> DaySession:
    """하루 일기 판별 결과 + 회전쌍 -> 적응형 세션 결과."""
    sess = DaySession(rotation=tuple(rotation))
    for q in sess.slots:
        lab = diary_labels.get(q, "NA")
        if lab == "O":
            sess.from_diary[q] = True
        elif lab == "X":
            sess.from_diary[q] = False
        else:  # NA -> 질문 필요
            sess.questions.append(q)
    sess.q9_flag = diary_labels.get("q9") == "O"
    return sess


def resolve_day(sess: DaySession, true_day: dict) -> dict:
    """E2E 시뮬레이션: 미언급 문항은 사용자가 정직하게 답했다고 가정(GT로 대체).

    true_day: {q: bool} 그날 실제 증상 발현 여부
    반환: 슬롯 문항의 최종 O/X {q: bool}
    """
    out = dict(sess.from_diary)
    for q in sess.questions:
        out[q] = bool(true_day[q])
    return out


def coverage_stats(sessions: list[DaySession]) -> dict:
    """일기 커버리지 통계: 평균 질문 수(5->x), 문항별 일기 충족률."""
    n = len(sessions)
    avg_q = sum(len(s.questions) for s in sessions) / n if n else 0.0
    per_item = {}
    for q in Q_KEYS:
        slot_days = [s for s in sessions if q in s.slots]
        if slot_days:
            filled = sum(1 for s in slot_days if q in s.from_diary)
            per_item[q] = filled / len(slot_days)
    return {"avg_questions_per_day": avg_q, "diary_fill_rate_by_item": per_item}
