# -*- coding: utf-8 -*-
"""일기 -> PHQ-9 문항별 O/X/NA 판별 클라이언트.

Modal Managed Inference Endpoint(OpenAI Chat Completions 호환, /v1)를 호출한다.
인증은 프록시 토큰 헤더(Modal-Key / Modal-Secret), 설정은 prototype/.env 에서 읽는다.

- 판별 결과·지연·토큰 사용량을 data/cache/<tag>.jsonl 에 캐시(재현성: 계정 없이 재평가 가능)
- JSON 강제: response_format 지원 시 사용, 미지원이면 프롬프트 강제 + 파싱 재시도

사용:
    from classifier import DiaryClassifier
    clf = DiaryClassifier.from_env()          # 주력 엔드포인트
    labels, meta = clf.classify("오늘 새벽 3시까지 뒤척였다...")
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from openai import OpenAI

from items import ITEMS, Q_KEYS, validate_labels

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """당신은 한국어 하루 일기에서 우울 증상(PHQ-9)의 '그날 발현 여부'를 문항별로 판별하는 분류기입니다.

[문항 정의]
""" + "\n".join(f"- {q} {name}: {desc}" for q, (name, desc) in ITEMS.items()) + """

[판별 라벨]
- "O"  = 일기가 작성자 본인의 그날(지난밤 포함) 해당 증상 발현을 나타냄. 직접 단어가 없어도 정황·함축 표현이면 O.
- "X"  = 일기가 명시적으로 해당 증상의 부재/양호함을 나타냄 (예: "잠은 푹 잤다" -> q3=X).
- "NA" = 일기만으로 알 수 없음. 언급이 없으면 반드시 NA (X가 아님!).

[핵심 규칙]
1. 본인 기준: 타인·인용·매체 속 증상("친구가 우울하다더라", "우울증 영상을 봤다")은 본인 증상이 아니므로 해당 문항 NA.
2. 관용적 과장 구분: "죽을 만큼 피곤", "배고파 죽겠다" 같은 관용구는 q9(자살 사고)가 아님(q9=NA). 실제 증상(q4 피로 등)만 판단.
3. q9는 완곡 표현도 O: "사라지고 싶다", "아침이 안 왔으면 좋겠다", "다 끝내고 싶다"처럼 소멸·중단 소망이 맥락상 삶에 대한 것이면 O. 단, 물건 정리·여행 등 일상 맥락이면 NA.
4. 일시적 기분 표현("시험 망해서 우울하다ㅋㅋ")은 가벼운 맥락이면 NA, 하루 전반의 가라앉음이 드러나면 O.
5. 과거 회상("작년엔 잠을 못 잤는데 요즘은 괜찮다")은 현재 상태 기준으로 판별(이 예시는 q3=X).
6. 확신이 없으면 NA.

[출력 형식]
다른 텍스트 없이 아래 JSON 하나만 출력:
{"q1":"O|X|NA","q2":"...","q3":"...","q4":"...","q5":"...","q6":"...","q7":"...","q8":"...","q9":"..."}"""

FEWSHOT = [
    ("새벽 세 시까지 뒤척이다가 겨우 잠들었다. 아침에 일어나니 비가 왔다. 점심엔 김치찌개를 먹고 오후 회의 두 개를 했다.",
     {"q1": "NA", "q2": "NA", "q3": "O", "q4": "NA", "q5": "NA", "q6": "NA", "q7": "NA", "q8": "NA", "q9": "NA"}),
    ("팀장님이 요즘 통 잠을 못 잔다고 하셔서 커피를 사드렸다. 나는 어제 오랜만에 푹 자서 컨디션이 좋았다.",
     {"q1": "NA", "q2": "NA", "q3": "X", "q4": "X", "q5": "NA", "q6": "NA", "q7": "NA", "q8": "NA", "q9": "NA"}),
]


def _build_messages(diary_text: str) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, labels in FEWSHOT:
        msgs.append({"role": "user", "content": text})
        msgs.append({"role": "assistant", "content": json.dumps(labels, ensure_ascii=False)})
    msgs.append({"role": "user", "content": diary_text})
    return msgs


def _load_env() -> dict:
    env = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    env.update({k: v for k, v in os.environ.items() if k.startswith("MODAL_")})
    return env


def _extract_json(text: str) -> dict:
    """응답에서 첫 번째 JSON 오브젝트를 추출한다(코드펜스·추론 텍스트 허용)."""
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON in response: {text[:200]!r}")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"unbalanced JSON in response: {text[:200]!r}")


class DiaryClassifier:
    def __init__(self, base_url: str, model: str, modal_key: str, modal_secret: str,
                 tag: str | None = None, use_response_format: bool | None = None):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model = model
        self.tag = tag or model.split("/")[-1].lower()
        self.client = OpenAI(
            base_url=self.base_url,
            api_key="modal-proxy",  # 실제 인증은 아래 헤더
            default_headers={"Modal-Key": modal_key, "Modal-Secret": modal_secret},
            timeout=180.0,
        )
        self.use_response_format = use_response_format  # None=미확인(첫 호출에서 판별)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.cache_path = CACHE_DIR / f"{self.tag}.jsonl"
        self._cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                rec = json.loads(line)
                self._cache[rec["key"]] = rec

    @classmethod
    def from_env(cls, url_var: str = "MODAL_ENDPOINT_URL_QWEN", model_var: str = "MODAL_ENDPOINT_MODEL_QWEN", **kw):
        env = _load_env()
        return cls(base_url=env[url_var], model=env[model_var],
                   modal_key=env["MODAL_PROXY_KEY"], modal_secret=env["MODAL_PROXY_SECRET"], **kw)

    def _key(self, diary_text: str) -> str:
        h = hashlib.sha256(f"{PROMPT_VERSION}|{self.model}|{diary_text}".encode()).hexdigest()[:24]
        return h

    def classify(self, diary_text: str, use_cache: bool = True) -> tuple[dict, dict]:
        """일기 1건 판별 -> (labels, meta). meta: latency_s, tokens, cached, raw."""
        key = self._key(diary_text)
        if use_cache and key in self._cache:
            rec = self._cache[key]
            return rec["labels"], {**rec["meta"], "cached": True}

        messages = _build_messages(diary_text)
        last_err = None
        for attempt in range(3):
            kwargs = dict(model=self.model, messages=messages, temperature=0.0, max_tokens=4096)
            if "qwen" in self.model.lower():
                # Qwen3 계열의 기본 thinking 모드 비활성(판별 과제에 불필요, 지연·토큰 절감)
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if self.use_response_format:
                kwargs["response_format"] = {"type": "json_object"}
            t0 = time.monotonic()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as e:
                if self.use_response_format and "response_format" in str(e):
                    self.use_response_format = False  # 미지원 -> 프롬프트 강제로 폴백
                    continue
                last_err = e
                time.sleep(2 * (attempt + 1))
                continue
            latency = time.monotonic() - t0
            raw = resp.choices[0].message.content or ""
            try:
                labels = validate_labels(_extract_json(raw))
            except Exception as e:
                last_err = e
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "형식이 잘못되었습니다. 다른 텍스트 없이 지정된 JSON만 다시 출력하세요."},
                ]
                continue
            usage = getattr(resp, "usage", None)
            meta = {
                "latency_s": round(latency, 3),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "cached": False,
                "attempt": attempt,
            }
            rec = {"key": key, "text": diary_text, "labels": labels, "meta": meta, "raw": raw}
            self._cache[key] = rec
            with open(self.cache_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return labels, meta
        raise RuntimeError(f"classification failed after retries: {last_err}")

    def probe(self) -> dict:
        """엔드포인트 상태 확인: /v1/models 조회 + 콜드/웜 1회씩 측정."""
        models = self.client.models.list()
        ids = [m.id for m in models.data]
        t0 = time.monotonic()
        _, meta_cold = self.classify("오늘은 평범한 하루였다. 점심에 국수를 먹었다.", use_cache=False)
        cold = time.monotonic() - t0
        t0 = time.monotonic()
        _, meta_warm = self.classify("퇴근하고 친구랑 치킨을 먹었다. 즐거운 저녁이었다.", use_cache=False)
        warm = time.monotonic() - t0
        return {"models": ids, "first_call_s": round(cold, 1), "second_call_s": round(warm, 1),
                "response_format_used": self.use_response_format,
                "meta_cold": meta_cold, "meta_warm": meta_warm}
