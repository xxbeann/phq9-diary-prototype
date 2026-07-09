# -*- coding: utf-8 -*-
"""q9(자살 사고) 안전 플래그 — 논문 3.3절 안전 규칙의 일기 확장.

설문 경로에서는 q9가 랜덤 회전에 포함된 시행(1/3)에서만 관찰되지만,
일기 경로에서는 매일 전 문항을 판별하므로 q9를 상시 감시할 수 있다.
(기존 한계 4.3절 ④의 부분 보완)

규칙: 어느 날이든 일기에서 q9=O가 감지되면, 추정 총점과 무관하게 즉시
위험 안내·전문가 연계를 트리거한다.
"""


def q9_flag_today(labels: dict) -> bool:
    """하루 판별 결과에서 위험 플래그 여부."""
    return labels.get("q9") == "O"


def q9_flag_period(daily_labels: list[dict]) -> bool:
    """기간(예: 14일) 전체에서 한 번이라도 위험 신호가 있었는지."""
    return any(q9_flag_today(d) for d in daily_labels)
