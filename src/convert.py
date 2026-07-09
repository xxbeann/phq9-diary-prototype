# -*- coding: utf-8 -*-
"""빈도->점수 환산과 동일가중 추정량 T-hat.

논문 3.3절의 규칙을 그대로 구현한다(experiment/src/hybrid.py와 동일 로직).
  - 2주(14일) 중 발현 일수 -> 문항 점수: 0~1일=0, 2~6일=1, 7~11일=2, 12~14일=3
  - T-hat = 9 * (5문항 점수 합) / 5, 범위 0~27
  - 표준 중증도 컷 [5, 10, 15, 20]
"""

DAYS_BANDS = ((0, 1), (2, 6), (7, 11), (12, 14))  # score 0..3
SEVERITY_EDGES = (5, 10, 15, 20)
SEVERITY_LABELS = ("정상", "경미", "중등도", "중등도-심함", "심함")
PROBABLE_CUT = 10  # 우울 의심(≥10)


def days_to_score(n_days: int) -> int:
    """14일 중 발현 일수 -> 0~3점."""
    if not 0 <= n_days <= 14:
        raise ValueError(f"n_days out of range: {n_days}")
    for score, (lo, hi) in enumerate(DAYS_BANDS):
        if lo <= n_days <= hi:
            return score
    raise AssertionError


def score_to_days_range(score: int) -> tuple[int, int]:
    """0~3점 -> 발현 일수 구간(역환산, 벤치 생성용)."""
    return DAYS_BANDS[score]


def t_hat(five_sum: float) -> float:
    """동일가중 추정량(논문 코드 3-1): 5문항 합을 0~27 척도로 복원."""
    return 9.0 * five_sum / 5.0


def classify_total(total: float) -> int:
    """0~27 총점 -> 중증도 등급 0~4."""
    level = 0
    for edge in SEVERITY_EDGES:
        if total >= edge:
            level += 1
    return level
