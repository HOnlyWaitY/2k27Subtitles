"""Tests for NbaTranslator catchphrase bypass, LRU cache, HTTP client, and stale-drop queue."""

import threading
import time

import httpx

from nba2k_subtitles.config import AppConfig, TranslationConfig
from nba2k_subtitles.glossary import NbaGlossary
from nba2k_subtitles.translate.translator import (
    NbaTranslator,
    TranslationWorker,
    clean_translation_output,
)
from nba2k_subtitles.types import RecognizedUtterance, SubtitleEvent


def test_clean_translation_output_strips_quotes_and_prefixes():
    assert clean_translation_output('译文：“库里超远三分命中！”') == "库里超远三分命中！"
    assert clean_translation_output('"詹姆斯战斧劈扣！"\n解释：这是一记扣篮') == "詹姆斯战斧劈扣！"


def test_translator_catchphrase_and_lru_cache():
    cfg = AppConfig()
    glossary = NbaGlossary(cfg.resolved_glossary_path(), cfg.glossary)
    calls = []

    def _handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.read().decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "詹姆斯快攻战斧劈扣！"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    translator = NbaTranslator("http://127.0.0.1:9999/v1", cfg.translation, glossary, client=client)

    # Catchphrase hits without calling LLM.
    zh, _, hit = translator.translate("BANG!")
    assert zh == "有了！一箭穿心！"
    assert hit is True
    assert len(calls) == 0

    # First novel sentence hits LLM and injects matched glossary hints.
    zh1, _, hit1 = translator.translate("LeBron with the fast break tomahawk!")
    assert zh1 == "詹姆斯快攻战斧劈扣！"
    assert hit1 is False
    assert len(calls) == 1
    assert "LeBron=詹姆斯" in calls[0]
    assert "fast break=快攻" in calls[0]

    # Repeated line hits LRU cache (zero extra LLM calls).
    zh2, _, hit2 = translator.translate("LeBron with the fast break tomahawk!")
    assert zh2 == "詹姆斯快攻战斧劈扣！"
    assert hit2 is True
    assert len(calls) == 1
    client.close()


def test_stale_drop_and_queue_eviction_prevent_lag_snowball():
    cfg = AppConfig()
    glossary = NbaGlossary(cfg.resolved_glossary_path(), cfg.glossary)
    tcfg = TranslationConfig(stale_drop_ms=120, max_queue_size=1)

    class SlowTranslator:
        def translate(self, english_text: str):
            time.sleep(0.05)
            return f"译:{english_text}", 50.0, False

        def close(self):
            return None

    received: list[SubtitleEvent] = []
    done = threading.Event()
    worker = TranslationWorker(SlowTranslator(), glossary, tcfg)

    def _on_sub(ev: SubtitleEvent) -> None:
        received.append(ev)
        if ev.utterance_id == 99:
            done.set()

    worker.start(on_subtitle=_on_sub)
    try:
        # Already stale utterance (>120 ms old) must be dropped immediately.
        old_ts = time.monotonic() - 1.0
        worker.submit(RecognizedUtterance(1, "Old play", old_ts, old_ts, 50.0, 200.0))
        # Fresh utterance must succeed.
        now = time.monotonic()
        worker.submit(RecognizedUtterance(99, "Curry drains it", now, now, 50.0, 200.0))
        assert done.wait(timeout=2.0)
    finally:
        worker.stop()

    assert worker.dropped_stale >= 1
    assert [e.utterance_id for e in received] == [99]


def test_pick_best_gpu_device_prefers_nvidia_over_igpu():
    from nba2k_subtitles.translate.llama_server import pick_best_gpu_device

    sample = (
        "Available devices:\n"
        "  Vulkan0: AMD Radeon(TM) Graphics (512 MiB, 512 MiB free)\n"
        "  Vulkan1: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 15000 MiB free)\n"
    )
    picked = pick_best_gpu_device(sample)
    assert picked is not None
    assert picked[0] == "Vulkan1"
    assert "5070 Ti" in picked[1]


def test_system_prompt_is_static_for_kv_cache_and_localhost_bypasses_proxy():
    from nba2k_subtitles.translate.translator import SYSTEM_PROMPT, _is_localhost_url

    cfg = AppConfig()
    glossary = NbaGlossary(cfg.resolved_glossary_path(), cfg.glossary)
    tr = NbaTranslator("http://127.0.0.1:5056/v1", cfg.translation, glossary)
    try:
        m1 = tr.build_messages("Curry hits a three!")
        m2 = tr.build_messages("LeBron drives to the rim!")
        assert m1[0]["content"] == SYSTEM_PROMPT
        assert m2[0]["content"] == SYSTEM_PROMPT
        assert "Curry=库里" in m1[1]["content"]
        assert _is_localhost_url("http://127.0.0.1:5056/v1") is True
        assert _is_localhost_url("https://api.openai.com/v1") is False
    finally:
        tr.close()


def test_translator_retries_when_model_replies_in_english():
    cfg = AppConfig()
    glossary = NbaGlossary(cfg.resolved_glossary_path(), cfg.glossary)
    responses = iter(["魔术 trailed 6分", "魔术落后6分"])

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": next(responses)}}]})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    tr = NbaTranslator("http://127.0.0.1:9999/v1", cfg.translation, glossary, client=client)
    try:
        zh, _, hit = tr.translate("The Magic trail by six.")
        assert hit is False
        assert zh == "魔术落后6分"
    finally:
        client.close()


def test_has_english_leak_catches_mixed_words_and_allows_acronyms():
    from nba2k_subtitles.translate.translator import has_english_leak

    assert has_english_leak("魔术 trailed 6分") is True
    assert has_english_leak("杰伊表现 Outstanding") is True
    assert has_english_leak("太 unreal 了") is True
    assert has_english_leak("格reg怎么看？") is True
    assert has_english_leak("MP 拿到两双，真是 NBA 级表现！") is False
    assert has_english_leak("PJ 塔克命中超远 Logo 三分！") is False



