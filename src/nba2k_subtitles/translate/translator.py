"""Low-latency NBA commentary translator with catchphrase bypass, KV-cache friendly prompt, LRU cache, and stale-drop."""

from __future__ import annotations

from collections import OrderedDict, deque
import re
import threading
import time
from typing import Protocol
import urllib.parse

import httpx

from ..config import TranslationConfig
from ..glossary import NbaGlossary, normalize_phrase
from ..types import (
    LatencyMetrics,
    ProviderKind,
    RecognizedUtterance,
    StatusCallback,
    SubtitleCallback,
    SubtitleEvent,
)

_PREFIX_RE = re.compile(r"^(?:译文|中文|翻译|字幕)\s*[:：]\s*")

# Keep SYSTEM_PROMPT 100% static (with zero literal score/clock examples that small models
# could hallucinate into unrelated cues!) so llama-server reuses its KV-cache prefix every call.
SYSTEM_PROMPT = (
    "你是NBA 2K专业中文篮球解说字幕翻译。"
    "将英文篮球解说准确译为自然、地道、简练的单行简体中文。"
    "规则：1.必须全部使用简体中文，不得夹杂英文单词（除NBA、MVP、DA等极少数专有缩写）；"
    "2.只译当前句，不要换行、不要解释、不要加引号、不要脑补未出现的上篮/三分/比分；"
    "3.区分分差与时间：by+数字表示领先分差（如by 10=领先10分），不是剩余秒数。"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_ALLOWED_EN_ACRONYMS = frozenset(
    {"MP", "NBA", "MVP", "DPOY", "FMVP", "SGA", "OKC", "KD", "AD", "PJ", "TJ", "JR", "JJ", "CJ", "DJ", "DA", "TNT", "ESPN", "LOGO"}
)
_PROMPT_LEAK_MARKERS = (
    "请把整句",
    "不要留英文",
    "仅输出最终",
    "只输出最终",
    "译成纯简体中文",
    "上面译文夹杂了英文",
    "残留了英文词",
)

_WORD_NUMBERS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty-one": 21, "twenty-two": 22, "twenty-three": 23, "twenty-four": 24, "twenty-five": 25,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_LEAD_BY_RE = re.compile(r"^by\s+([a-z0-9-]+)[\.\!\?]?$", re.IGNORECASE)
_BARE_SCORE_RE = re.compile(r"^(\d{1,3}|[a-z-]+)[\.\!\?]?$", re.IGNORECASE)
_HERES_ENTITY_RE = re.compile(r"^(?:and\s+)?(?:now\s+)?(?:here'?s|here\s+is)\s+(.+?)[\.\!\?]?$", re.IGNORECASE)
_CHECKED_IN_RE = re.compile(r"^(?:and\s+)?(?:now\s+)?(.+?)(?:'s|\s+has|\s+is)?\s+check(?:ed)?[-\s]+in[\.\!\?]?$", re.IGNORECASE)
_POSSESSIVE_ENTITY_RE = re.compile(r"^(.+?)'s[\.\!\?]?$", re.IGNORECASE)


def _parse_number_token(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return _WORD_NUMBERS.get(low)


def lookup_deterministic_translation(text: str, glossary: NbaGlossary) -> str | None:
    """Zero-latency deterministic rules for short NBA calls that small LLMs frequently misinterpret.

    Handles:
    - "By 16" / "By seven." -> "领先16分。" (stops LLM guessing "还剩16秒")
    - Bare PA score readouts ("72.", "Fifty") -> "72分" / "50分" (stops "剩余时间72秒")
    - "Here's O'Neal." / "Now here's Rush." -> "奥尼尔持球。" (stops hallucinated "上篮得分")
    - "O'Neal's check-in" / "MP's checked in." -> "奥尼尔替补上场。"
    - "MP's" / "O'Neal's" -> "黄宗佳的" / "奥尼尔的"
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    m_lead = _LEAD_BY_RE.match(cleaned)
    if m_lead:
        num = _parse_number_token(m_lead.group(1))
        if num is not None and 1 <= num <= 60:
            return f"领先{num}分。"

    m_score = _BARE_SCORE_RE.match(cleaned)
    if m_score:
        tok = m_score.group(1)
        # Skip single-word basketball calls like "Three" (handled by catchphrases: "三分命中！")
        if tok.lower() not in ("one", "two", "three"):
            num = _parse_number_token(tok)
            if num is not None and 4 <= num <= 199:
                return f"{num}分。"

    m_heres = _HERES_ENTITY_RE.match(cleaned)
    if m_heres:
        who = glossary.lookup_exact_entity(m_heres.group(1))
        if who:
            return f"{who}持球。"

    m_check = _CHECKED_IN_RE.match(cleaned)
    if m_check:
        who = glossary.lookup_exact_entity(m_check.group(1))
        if who:
            return f"{who}替补上场。"

    m_poss = _POSSESSIVE_ENTITY_RE.match(cleaned)
    if m_poss:
        who = glossary.lookup_exact_entity(m_poss.group(1))
        if who:
            return f"{who}的"

    return None


def _has_chinese(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def has_prompt_leak(text: str) -> bool:
    """Return True if a small LLM accidentally echoed translation instructions."""
    if not text:
        return False
    return any(marker in text for marker in _PROMPT_LEAK_MARKERS)


def find_leaked_english_words(text: str) -> list[str]:
    """Return list of untranslated English words leaked into Chinese output."""
    if not text.strip():
        return []
    leaks: list[str] = []
    for word in _EN_WORD_RE.findall(text):
        if word.upper() in _ALLOWED_EN_ACRONYMS:
            continue
        if len(word) >= 3 or word.islower():
            if word not in leaks:
                leaks.append(word)
    return leaks


def has_english_leak(text: str) -> bool:
    """Return True if output has no Chinese OR leaks untranslated English words like 'trailed'/'unreal'."""
    if not text.strip():
        return False
    if not _has_chinese(text):
        return True
    return bool(find_leaked_english_words(text))


def _is_localhost_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def estimate_display_seconds(text: str) -> float:
    """Compute natural reading time for a Chinese broadcast subtitle line."""
    chars = len(text.strip())
    return max(2.2, min(5.5, 1.8 + chars / 8.0))


def clean_translation_output(raw: str) -> str:
    """Strip accidental quotes, prefixes, or newlines from small LLM outputs."""
    text = raw.strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _PREFIX_RE.sub("", lines[0]).strip()
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"')
        or (text[0] == "“" and text[-1] == "”")
        or (text[0] == "'" and text[-1] == "'")
    ):
        text = text[1:-1].strip()
    return " ".join(text.split())


class TextTranslatorProtocol(Protocol):
    """Protocol implemented by NbaTranslator (allows fast deterministic mocking in tests)."""

    def translate(self, english_text: str) -> tuple[str, float, bool]:
        """Return (chinese_text, translate_ms, cache_hit)."""
        ...

    def close(self) -> None:
        ...


class NbaTranslator:
    """OpenAI-compatible client tailored for ultra-low-latency local llama-server translation."""

    def __init__(
        self,
        base_url: str,
        config: TranslationConfig,
        glossary: NbaGlossary,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.config = config
        self.glossary = glossary
        self._owns_client = client is None
        trust_env = not _is_localhost_url(self.base_url)
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(config.timeout_s, connect=2.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            trust_env=trust_env,
        )
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._recent_en: deque[str] = deque(maxlen=max(1, config.context_turns))
        self._lock = threading.Lock()
        self._http_lock = threading.Lock()

    def _cache_get(self, key: str) -> str | None:
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_put(self, key: str, value: str) -> None:
        if self.config.cache_size <= 0 or not key or not value:
            return
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.config.cache_size:
                self._cache.popitem(last=False)

    def _apply_mycareer_zh(self, zh: str) -> str:
        """Consistently enforce the user's custom Chinese MyCareer name (e.g. MP -> 黄宗佳)."""
        en = self.glossary.config.mycareer_name_en.strip()
        target_zh = self.glossary.config.mycareer_name_zh.strip()
        if not zh or not en or not target_zh or en.lower() == target_zh.lower():
            return zh
        return re.sub(rf"(?<![A-Za-z0-9]){re.escape(en)}(?![A-Za-z0-9])", target_zh, zh, flags=re.IGNORECASE)

    def build_messages(self, english_text: str, *, force_chinese: bool = False) -> list[dict[str, str]]:
        """Keep system prompt 100% static for KV-cache hit; attach compact matched terms to user msg."""
        user_parts: list[str] = []
        hints = self.glossary.format_prompt_hints(english_text, limit=6)
        if hints:
            user_parts.append(f"[术语:{hints}]")
        if self.config.context_turns > 0 and self._recent_en:
            user_parts.append(f"[上句:{self._recent_en[-1]}]")
        if force_chinese:
            user_parts.append("[纯中文]")
        user_parts.append(english_text)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": " ".join(user_parts)},
        ]

    def build_rewrite_messages(self, english_text: str, leaky_draft: str) -> list[dict[str, str]]:
        """Two-turn self-correction naming the exact leaked English words so Qwen replaces all of them."""
        base = self.build_messages(english_text, force_chinese=False)
        base.append({"role": "assistant", "content": leaky_draft})
        leaks = find_leaked_english_words(leaky_draft)
        if leaks:
            bad_list = "、".join(leaks[:4])
            prompt = (
                f"上面译文中夹杂了英文词（{bad_list}），"
                "请把这些英文词全部改写为自然简体中文，严禁保留英文字母，只输出最终单行中文。"
            )
        else:
            prompt = "请把上面译文中夹杂的英文词全部改写为自然简体中文，不要留英文，只输出最终单行中文。"
        base.append({"role": "user", "content": prompt})
        return base

    def _query_llm(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> str:
        payload = {
            "model": self.config.api_model if self.config.backend == "openai_compatible" else "local",
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": 52,
            "stop": ["\n"],
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        with self._http_lock:
            resp = self._client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return clean_translation_output(str(data["choices"][0]["message"]["content"]))

    def translate(self, english_text: str) -> tuple[str, float, bool]:
        """Translate an English NBA commentary utterance to pure single-line Chinese."""
        t0 = time.perf_counter()
        corrected = self.glossary.correct_asr_text(english_text)
        if not corrected:
            return "", 0.0, True

        # 1. Zero-latency instant catchphrase bypass ("Bang!", "Two shots.", "First team foul.", etc.).
        instant = self.glossary.lookup_catchphrase(corrected)
        if instant is not None:
            if self.config.context_turns > 0:
                self._recent_en.append(corrected)
            return instant, (time.perf_counter() - t0) * 1000.0, True

        # 1b. Zero-latency exact player/team/entity bypass ("MP", "LeBron James", "Cleveland Cavaliers", etc.).
        entity = self.glossary.lookup_exact_entity(corrected)
        if entity is not None:
            if self.config.context_turns > 0:
                self._recent_en.append(corrected)
            return entity, (time.perf_counter() - t0) * 1000.0, True

        # 1c. Zero-latency deterministic NBA patterns ("By 16", "Here's O'Neal.", "72.", "O'Neal's check-in").
        det = lookup_deterministic_translation(corrected, self.glossary)
        if det is not None:
            if self.config.context_turns > 0:
                self._recent_en.append(corrected)
            return det, (time.perf_counter() - t0) * 1000.0, True

        # 2. LRU translation cache for repeated 2K lines.
        cache_key = normalize_phrase(corrected)
        cached = self._cache_get(cache_key)
        if cached is not None:
            if self.config.context_turns > 0:
                self._recent_en.append(corrected)
            return self._apply_mycareer_zh(cached), (time.perf_counter() - t0) * 1000.0, True

        # 3. Query local llama-server; rewrite via targeted 2-turn self-correction if English leaks.
        zh = self._query_llm(self.build_messages(corrected, force_chinese=False), temperature=0.1)
        if zh and (has_english_leak(zh) or has_prompt_leak(zh)):
            retry_zh = self._query_llm(self.build_rewrite_messages(corrected, zh), temperature=0.25)
            if retry_zh and _has_chinese(retry_zh) and not has_prompt_leak(retry_zh):
                if not has_english_leak(retry_zh) or not _has_chinese(zh) or has_prompt_leak(zh):
                    zh = retry_zh
        zh = self._apply_mycareer_zh(zh)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if zh:
            if _has_chinese(zh) and not has_english_leak(zh) and not has_prompt_leak(zh):
                self._cache_put(cache_key, zh)
            if self.config.context_turns > 0:
                self._recent_en.append(corrected)
        return zh, elapsed_ms, False

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class TranslationWorker:
    """Asynchronous translator with Veyra-inspired stale-drop queue protection."""

    def __init__(
        self,
        translator: TextTranslatorProtocol,
        glossary: NbaGlossary,
        config: TranslationConfig,
    ) -> None:
        self.translator = translator
        self.glossary = glossary
        self.config = config
        self._cond = threading.Condition()
        self._queue: deque[RecognizedUtterance] = deque()
        self._running = False
        self._thread: threading.Thread | None = None
        self._on_subtitle: SubtitleCallback | None = None
        self._on_status: StatusCallback | None = None
        self.dropped_stale = 0
        self.dropped_overflow = 0
        self.translated_count = 0

    def start(
        self,
        on_subtitle: SubtitleCallback,
        on_status: StatusCallback | None = None,
    ) -> None:
        self._on_subtitle = on_subtitle
        self._on_status = on_status
        self._running = True
        self._thread = threading.Thread(target=self._run, name="nba-translator", daemon=True)
        self._thread.start()

    def submit(self, utterance: RecognizedUtterance) -> None:
        """Enqueue a recognized utterance; drop stale or evict oldest if queue is full."""
        corrected = self.glossary.correct_asr_text(utterance.text)
        if not corrected:
            return
        if utterance.is_draft:
            if self._on_subtitle is not None:
                self._on_subtitle(
                    SubtitleEvent(
                        utterance_id=utterance.utterance_id,
                        original=corrected,
                        translation="",
                        provider=ProviderKind.LIVE_ASR,
                        is_draft=True,
                        speech_end_at=utterance.speech_end_at,
                        display_seconds=2.0,
                        metrics=LatencyMetrics(
                            buf_ms=round(utterance.buf_ms, 1),
                            vad_wait_ms=utterance.vad_wait_ms,
                            asr_ms=utterance.asr_ms,
                            total_ms=utterance.vad_wait_ms + utterance.asr_ms,
                        ),
                    )
                )
            return

        if self.config.stale_drop_ms > 0:
            age_ms = (time.monotonic() - utterance.speech_end_at) * 1000.0
            if age_ms > self.config.stale_drop_ms:
                self.dropped_stale += 1
                return

        updated = RecognizedUtterance(
            utterance_id=utterance.utterance_id,
            text=corrected,
            speech_start_at=utterance.speech_start_at,
            speech_end_at=utterance.speech_end_at,
            asr_ms=utterance.asr_ms,
            vad_wait_ms=utterance.vad_wait_ms,
            buf_ms=utterance.buf_ms,
            is_draft=False,
        )
        max_q = max(1, int(self.config.max_queue_size))
        with self._cond:
            while len(self._queue) >= max_q:
                self._queue.popleft()
                self.dropped_overflow += 1
            self._queue.append(updated)
            self._cond.notify()

    def stop(self, drain: bool = False) -> None:
        with self._cond:
            if not drain:
                self._queue.clear()
            self._running = False
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.translator.close()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and self._running:
                    self._cond.wait(timeout=0.2)
                if not self._queue and not self._running:
                    break
                item = self._queue.popleft()

            now = time.monotonic()
            age_ms = (now - item.speech_end_at) * 1000.0
            if self.config.stale_drop_ms > 0 and age_ms > self.config.stale_drop_ms:
                self.dropped_stale += 1
                continue

            try:
                zh, translate_ms, cache_hit = self.translator.translate(item.text)
            except Exception as exc:
                if self._on_status is not None:
                    self._on_status(f"翻译请求失败: {exc}")
                continue

            if not zh:
                continue
            finished = time.monotonic()
            total_ms = max(
                item.vad_wait_ms + item.asr_ms + translate_ms,
                (finished - item.speech_end_at) * 1000.0 + item.vad_wait_ms,
            )
            self.translated_count += 1
            event = SubtitleEvent(
                utterance_id=item.utterance_id,
                original=item.text,
                translation=zh,
                provider=ProviderKind.LIVE_ASR,
                is_draft=False,
                created_at=finished,
                speech_end_at=item.speech_end_at,
                display_seconds=estimate_display_seconds(zh),
                metrics=LatencyMetrics(
                    buf_ms=round(item.buf_ms, 1),
                    vad_wait_ms=round(item.vad_wait_ms, 1),
                    asr_ms=round(item.asr_ms, 1),
                    translate_ms=round(translate_ms, 1),
                    total_ms=round(total_ms, 1),
                    cache_hit=cache_hit,
                ),
            )
            if self._on_subtitle is not None:
                self._on_subtitle(event)
