"""Unit tests for Phase 2 XAudio2 dry-stem wire protocol, dual-lane processor, arbiter, and web overlay."""

from __future__ import annotations

from pathlib import Path
import threading
import time

import numpy as np

from nba2k_subtitles.cache.dry_stem_cache import DryStemCache
from nba2k_subtitles.config import AudioConfig, GlossaryConfig, HudConfig
from nba2k_subtitles.glossary import NbaGlossary
from nba2k_subtitles.providers.xaudio2_provider import (
    CH_COMMENTARY,
    CH_PA_DJ,
    FLAG_EOS,
    MSG_AUDIO_CHUNK,
    MSG_HELLO,
    MSG_VOICE_CREATE,
    MSG_VOICE_END,
    MSG_VOICE_START,
    DryStemSessionProcessor,
    feed_binary_stream,
    pack_pipe_packet,
    resample_mono_to_16k,
)
from nba2k_subtitles.types import (
    HybridArbiter,
    LatencyMetrics,
    ProviderKind,
    SubtitleChannel,
    SubtitleEvent,
)
from nba2k_subtitles.ui.web_overlay import WebOverlayServer


class _CountingAsr:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    def decode(self, samples_16k: np.ndarray, sample_rate: int = 16000) -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class _CountingTranslator:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.calls = 0

    def translate(self, text: str) -> tuple[str, float, bool]:
        self.calls += 1
        return self.mapping.get(text, f"译:{text}"), 12.0, False


def _pcm16_48k_tone(freq_hz: float, seconds: float, amp: float = 0.5) -> bytes:
    t = np.arange(int(48000 * seconds), dtype=np.float32) / 48000.0
    env = np.sin(np.pi * t / seconds).astype(np.float32)
    wave = np.sin(2.0 * np.pi * freq_hz * t) * env * amp
    return np.clip(np.round(wave * 32767.0), -32768, 32767).astype("<i2").tobytes()


def _make_glossary() -> NbaGlossary:
    repo_glossary = Path(__file__).resolve().parents[1] / "data" / "nba_glossary.json"
    return NbaGlossary(repo_glossary, GlossaryConfig(season_packs=["2003_04"]))


def _feed_bytes_via_reader(raw: bytes, proc: DryStemSessionProcessor) -> None:
    pos = [0]

    def _read_exact(n: int) -> bytes | None:
        if pos[0] + n > len(raw):
            return None
        chunk = raw[pos[0] : pos[0] + n]
        pos[0] += n
        return chunk

    feed_binary_stream(_read_exact, proc, threading.Event())
    assert pos[0] == len(raw)


def test_resample_48k_to_16k_leftover_continuity() -> None:
    full = np.linspace(-0.5, 0.5, 300, dtype=np.float32)
    ref, rem_ref = resample_mono_to_16k(full, 48000)
    assert rem_ref.size == 0
    assert ref.size == 100

    # Split at non-multiple-of-3 boundaries (101, 100, 99)
    parts = []
    leftover = np.empty(0, dtype=np.float32)
    for chunk in (full[:101], full[101:201], full[201:]):
        out, leftover = resample_mono_to_16k(chunk, 48000, leftover)
        parts.append(out)
    assert leftover.size == 0
    joined = np.concatenate(parts)
    assert np.allclose(joined, ref, atol=1e-6)


def test_binary_stream_short_clip_cache_hit_and_pa_channel(tmp_path: Path) -> None:
    cache = DryStemCache(tmp_path / "cache.sqlite3")
    asr = _CountingAsr(["McGrady buries the jumper!", "Three pointer by Tracy McGrady!"])
    trans = _CountingTranslator(
        {
            "McGrady buries the jumper!": "麦迪稳稳命中跳投！",
            "Three pointer by Tracy McGrady!": "三分命中——特雷西·麦迪！",
        }
    )
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=True),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=cache,
    )

    events: list[SubtitleEvent] = []
    statuses: list[str] = []
    proc.start(on_subtitle=events.append, on_status=statuses.append)

    comm_pcm = _pcm16_48k_tone(320.0, 0.7, amp=0.6)
    pa_pcm = _pcm16_48k_tone(480.0, 0.6, amp=0.55)

    # First pass: HELLO + S8 commentary voice + S5 PA voice
    stream = b"".join(
        [
            pack_pipe_packet(MSG_HELLO, 0, 0, 8, 5),
            pack_pipe_packet(MSG_VOICE_CREATE, CH_COMMENTARY, 0, 101, 48000),
            pack_pipe_packet(MSG_VOICE_START, CH_COMMENTARY, 0, 101, 48000),
            pack_pipe_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 101, 48000, comm_pcm),
            pack_pipe_packet(MSG_VOICE_END, CH_COMMENTARY, 0, 101, 48000),
            pack_pipe_packet(MSG_VOICE_CREATE, CH_PA_DJ, 0, 102, 48000),
            pack_pipe_packet(MSG_AUDIO_CHUNK, CH_PA_DJ, FLAG_EOS, 102, 48000, pa_pcm),
        ]
    )
    _feed_bytes_via_reader(stream, proc)

    deadline = time.monotonic() + 3.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert any("解说 S8" in s and "DJ S5" in s for s in statuses)
    assert len(events) == 2
    by_ch = {ev.channel: ev for ev in events}
    assert by_ch[SubtitleChannel.COMMENTARY].translation == "麦迪稳稳命中跳投！"
    assert by_ch[SubtitleChannel.COMMENTARY].provider == ProviderKind.XAUDIO2_DRY
    assert by_ch[SubtitleChannel.PA_DJ].translation == "三分命中——特雷西·麦迪！"
    assert by_ch[SubtitleChannel.PA_DJ].provider == ProviderKind.XAUDIO2_DRY
    assert asr.calls == 2
    assert trans.calls == 2
    assert cache.count() == 2

    # Second pass: replay same S8 clip -> MUST hit SQLite cache with 0 new ASR/LLM calls!
    replay_stream = pack_pipe_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 201, 48000, comm_pcm)
    _feed_bytes_via_reader(replay_stream, proc)

    deadline = time.monotonic() + 3.0
    while len(events) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(events) == 3
    cached_ev = events[2]
    assert cached_ev.channel == SubtitleChannel.COMMENTARY
    assert cached_ev.provider == ProviderKind.FINGERPRINT
    assert cached_ev.metrics.cache_hit is True
    assert cached_ev.translation == "麦迪稳稳命中跳投！"
    assert asr.calls == 2
    assert trans.calls == 2

    # Disable PA channel dynamically -> S5 packets should be ignored
    proc.audio_config.enable_pa_channel = False
    ignored_pa = pack_pipe_packet(MSG_AUDIO_CHUNK, CH_PA_DJ, FLAG_EOS, 202, 48000, pa_pcm)
    _feed_bytes_via_reader(ignored_pa, proc)
    time.sleep(0.15)
    assert len(events) == 3

    proc.stop(drain=True)
    cache.close()


def test_prebuffered_clip_flushes_on_idle_without_eos(tmp_path: Path) -> None:
    """Simulates NBA 2K27 submitting a complete 1.2s clip in 30ms without EOS."""
    asr = _CountingAsr(["Yao Ming with the turnaround hook!"])
    trans = _CountingTranslator({"Yao Ming with the turnaround hook!": "姚明转身勾手命中！"})
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=False),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=None,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)

    pcm = _pcm16_48k_tone(290.0, 1.2, amp=0.5)
    t0 = 100.0
    proc.handle_packet(MSG_VOICE_CREATE, CH_COMMENTARY, 0, 301, 48000, b"", now=t0)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, 0, 301, 48000, pcm, now=t0 + 0.02)

    # Trigger idle check at t0 + 0.25s (> 0.14s IDLE_FLUSH_SECONDS)
    proc.poll_timeouts(now=t0 + 0.25)

    deadline = time.monotonic() + 2.0
    while len(events) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(events) == 1
    assert events[0].translation == "姚明转身勾手命中！"
    proc.stop(drain=True)


def test_long_dry_monologue_splits_at_quiet_trough() -> None:
    """Long stories (>3.0s) must stream-emit first segment before the voice ends."""
    asr = _CountingAsr(["First half of the story.", "Second half of the story."])
    trans = _CountingTranslator(
        {
            "First half of the story.": "上半段故事解说。",
            "Second half of the story.": "下半段故事解说。",
        }
    )
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=False),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=None,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)

    # Sustained speech (2.4s) + quiet word gap (0.25s) + sustained speech (1.05s) = 3.7s (> 3.4s split threshold)
    t1 = np.arange(int(48000 * 2.4), dtype=np.float32) / 48000.0
    part1 = np.clip(np.round(np.sin(2.0 * np.pi * 300.0 * t1) * 0.5 * 32767.0), -32768, 32767).astype("<i2").tobytes()
    pause = np.zeros(int(48000 * 0.25), dtype="<i2").tobytes()
    t2 = np.arange(int(48000 * 1.05), dtype=np.float32) / 48000.0
    part2 = np.clip(np.round(np.sin(2.0 * np.pi * 340.0 * t2) * 0.5 * 32767.0), -32768, 32767).astype("<i2").tobytes()

    # Keep synthetic timestamps ahead of real monotonic time so background ticker does not prematurely flush
    t0 = time.monotonic() + 60.0
    proc.handle_packet(MSG_VOICE_CREATE, CH_COMMENTARY, 0, 401, 48000, b"", now=t0)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, 0, 401, 48000, part1 + pause + part2, now=t0 + 0.05)

    # First slice should emit immediately without waiting for EOS or VOICE_END
    deadline = time.monotonic() + 2.0
    while len(events) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(events) == 1
    assert events[0].translation == "上半段故事解说。"
    assert 2200.0 <= events[0].metrics.buf_ms <= 2900.0

    # Sending VOICE_END flushes the remaining second half cleanly
    proc.handle_packet(MSG_VOICE_END, CH_COMMENTARY, 0, 401, 48000, b"", now=t0 + 1.0)
    deadline = time.monotonic() + 2.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(events) == 2
    assert events[1].translation == "下半段故事解说。"
    proc.stop(drain=True)


def test_2k27_340ms_streaming_cadence_does_not_fragment() -> None:
    """Replays NBA 2K27's exact 8x340ms pre-buffer burst + 340ms refill cadence.

    Verifies that a 3.05s commentary line (8 burst chunks + 1 refill chunk 340ms later)
    is NOT prematurely flushed at 2.71s + 0.34s confetti, and merges into ONE complete cue.
    """
    asr = _CountingAsr(["Welcome everyone to the NBA on 2K Sports!"])
    trans = _CountingTranslator(
        {"Welcome everyone to the NBA on 2K Sports!": "欢迎各位收看 2K 体育带来的 NBA 赛事！"}
    )
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=False),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=None,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)

    chunk_340ms = _pcm16_48k_tone(310.0, 0.34, amp=0.5)
    t0 = time.monotonic() + 60.0
    proc.handle_packet(MSG_VOICE_CREATE, CH_COMMENTARY, 0, 501, 48000, b"", now=t0)

    # Burst of 8 x 340 ms = 2.72 s within 30 ms
    for i in range(8):
        proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, 0, 501, 48000, chunk_340ms, now=t0 + i * 0.004)

    # Poll at +0.20s and +0.34s: MUST NOT flush early because total >= 2.55s (streaming voice!)
    proc.poll_timeouts(now=t0 + 0.25)
    proc.poll_timeouts(now=t0 + 0.36)
    time.sleep(0.08)
    assert len(events) == 0

    # 9th 340ms chunk arrives at +0.37s -> total becomes 3.06s (< 3.4s split threshold)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, 0, 501, 48000, chunk_340ms, now=t0 + 0.37)

    # Poll at +0.37 + 0.34s (still < 0.65s): still waiting in case a 10th chunk arrives
    proc.poll_timeouts(now=t0 + 0.71)
    time.sleep(0.05)
    assert len(events) == 0

    # No 10th chunk arrives -> at +0.37 + 0.70s (>= 0.65s), flushes ONE complete 3.06s cue!
    proc.poll_timeouts(now=t0 + 1.07)
    deadline = time.monotonic() + 2.0
    while len(events) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(events) == 1
    assert events[0].metrics.buf_ms > 2950.0
    assert events[0].translation == "欢迎各位收看 2K 体育带来的 NBA 赛事！"
    assert asr.calls == 1
    proc.stop(drain=True)


def test_mm_hmm_and_dangling_words_are_filtered_and_supersonics_fixed() -> None:
    from nba2k_subtitles.audio.vad_asr import is_valid_speech_text

    for junk in ("Mm-hmm.", "Uh-huh.", "The", "This", "It's", "and"):
        assert is_valid_speech_text(junk) is False

    glossary = _make_glossary()
    assert glossary.correct_asr_text("We've got the Seattle Super Science tonight.") == (
        "We've got the Seattle SuperSonics tonight."
    )
    assert glossary.correct_asr_text("Pastor Lewis.") == "pass to Lewis."
    assert glossary.correct_asr_text("Green on Alan.") == "screen on Allen."
    assert glossary.correct_asr_text("Zurad Manovich.") == "pass to Radmanovic."
    assert glossary.correct_asr_text("Alan shot us off.") == "Allen shot is off."
    assert glossary.correct_asr_text("Seattle Fowl") == "Seattle foul"
    assert glossary.correct_asr_text("Ellen dresses") == "Allen drives"
    assert glossary.lookup_catchphrase("Two shots.") == "两次罚球！"
    assert glossary.lookup_catchphrase("First team foul.") == "全队第1次犯规。"


def test_intact_4_2s_sentence_is_not_prematurely_split_without_pause() -> None:
    """A continuous 4.2s sentence with no 160ms silence break stays 100% intact (no orphan last word)."""
    asr = _CountingAsr(["He made the decision to huddle up with his guys and talk about strategy."])
    trans = _CountingTranslator(
        {"He made the decision to huddle up with his guys and talk about strategy.": "他决定召集队友围在一起商讨战术。"}
    )
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=False),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=None,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)

    # Continuous 4.2s speech (no >=160ms silence gap), below 5.2s hard cap
    t = np.arange(int(48000 * 4.2), dtype=np.float32) / 48000.0
    speech = np.clip(np.round(np.sin(2.0 * np.pi * 300.0 * t) * 0.5 * 32767.0), -32768, 32767).astype("<i2").tobytes()
    t0 = time.monotonic() + 60.0
    proc.handle_packet(MSG_VOICE_CREATE, CH_COMMENTARY, 0, 601, 48000, b"", now=t0)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, 0, 601, 48000, speech, now=t0 + 0.05)

    time.sleep(0.08)
    assert len(events) == 0  # Not prematurely split at 3.4s!

    proc.handle_packet(MSG_VOICE_END, CH_COMMENTARY, 0, 601, 48000, b"", now=t0 + 0.4)
    deadline = time.monotonic() + 2.0
    while len(events) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(events) == 1
    assert events[0].metrics.buf_ms >= 4150.0
    proc.stop(drain=True)


def test_dry_stem_cache_auto_heals_stale_leaky_entries(tmp_path: Path) -> None:
    """Previously cached English-leaking or prompt-leaking rows must be bypassed and overwritten."""
    from nba2k_subtitles.cache.dry_stem_cache import compute_dry_stem_hashes

    cache = DryStemCache(tmp_path / "heal.sqlite3")
    pcm = _pcm16_48k_tone(330.0, 0.75, amp=0.55)
    pcm_16k, _ = resample_mono_to_16k(
        np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0,
        48000,
    )
    ex_h, norm_h = compute_dry_stem_hashes(pcm_16k)
    # Seed a corrupted v0.2.1 cache row (non-deterministic sentence with English leak)
    cache.store(ex_h, norm_h, "commentary", 750, "This kind of effort is amazing.", "这种拼劲真是 amazing。")

    asr = _CountingAsr(["This kind of effort is amazing."])
    trans = _CountingTranslator({"This kind of effort is amazing.": "这种拼劲太惊人了。"})
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=True),
        recognizer=asr,
        translator=trans,
        glossary=_make_glossary(),
        cache=cache,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)

    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 701, 48000, pcm)
    deadline = time.monotonic() + 2.0
    while len(events) < 1 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(events) == 1
    assert events[0].provider == ProviderKind.XAUDIO2_DRY
    assert events[0].translation == "这种拼劲太惊人了。"

    # Subsequent replay hits the newly healed SQLite row in 0ms!
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 702, 48000, pcm)
    deadline = time.monotonic() + 2.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert len(events) == 2
    assert events[1].provider == ProviderKind.FINGERPRINT
    assert events[1].translation == "这种拼劲太惊人了。"
    assert asr.calls == 1
    proc.stop(drain=True)
    cache.close()


def test_exact_entity_bypass_prevents_pa_hallucination_and_prompt_leak() -> None:
    import json
    import httpx
    from nba2k_subtitles.config import TranslationConfig
    from nba2k_subtitles.translate.translator import NbaTranslator

    llm_calls = [0]

    def _handler(req: httpx.Request) -> httpx.Response:
        llm_calls[0] += 1
        data = json.loads(req.read().decode("utf-8"))
        last_msg = data["messages"][-1]["content"]
        # First call leaks English, second call (targeted 2-turn rewrite naming 'amazing') returns clean Chinese
        if "夹杂了英文词（amazing）" in last_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": "这种拼劲真是太惊人了。"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "这种拼劲真是 amazing。"}}]})

    glossary = _make_glossary()
    glossary.set_mycareer_name("MP", "黄宗佳")
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    tr = NbaTranslator("http://127.0.0.1:9999/v1", TranslationConfig(), glossary, client=client)

    # Bare player names on PA/DJ must bypass LLM with 0 calls!
    zh_mp, _, hit_mp = tr.translate("MP")
    zh_wagner, _, hit_wagner = tr.translate("Dewan Wagner")
    zh_z, _, hit_z = tr.translate("Cedrunus Ilgoskis.")
    assert (zh_mp, hit_mp) == ("黄宗佳", True)
    assert (zh_wagner, hit_wagner) == ("达胡安·瓦格纳", True)
    assert (zh_z, hit_z) == ("扎伊德鲁纳斯·伊尔戈斯卡斯", True)
    assert llm_calls[0] == 0

    # Sentence with English leak triggers 2-turn targeted rewrite naming the exact leaked word
    zh_clean, _, hit_clean = tr.translate("This kind of effort is amazing.")
    assert zh_clean == "这种拼劲真是太惊人了。"
    assert hit_clean is False
    assert llm_calls[0] == 2


def test_v031_deterministic_lead_score_heres_mycareer_and_smart_cache_heal(tmp_path: Path) -> None:
    import httpx
    from nba2k_subtitles.cache.dry_stem_cache import compute_dry_stem_hashes
    from nba2k_subtitles.config import TranslationConfig
    from nba2k_subtitles.translate.translator import NbaTranslator

    g = _make_glossary()
    g.set_mycareer_name("MP", "黄宗佳")

    # Lakers/Cavs phonetic fixes
    assert g.correct_asr_text("Past the shack.") == "pass to Shaq."
    assert g.correct_asr_text("O'Neill with the steel!") == "O'Neal with the steal!"
    assert g.correct_asr_text("Fourteen foul.") == "fourth team foul."
    assert g.correct_asr_text("Gicks to Bryant.") == "kicks to Bryant."
    assert g.correct_asr_text("One for foreshooting.") == "One for four shooting."

    llm_calls = [0]

    def _handler(req: httpx.Request) -> httpx.Response:
        llm_calls[0] += 1
        # Simulate LLM returning raw "MP" despite custom MyCareer name -> must be replaced to 黄宗佳!
        return httpx.Response(200, json={"choices": [{"message": {"content": "MP完成暴力封盖！"}}]})

    client = httpx.Client(transport=httpx.MockTransport(_handler))
    tr = NbaTranslator("http://127.0.0.1:9999/v1", TranslationConfig(), g, client=client)

    # Zero-latency deterministic NBA patterns (0 LLM calls!)
    assert tr.translate("By 16")[0] == "领先16分。"
    assert tr.translate("By seven.")[0] == "领先7分。"
    assert tr.translate("72.")[0] == "72分。"
    assert tr.translate("Fifty")[0] == "50分。"
    assert tr.translate("Here's Sheck.")[0] == "奥尼尔持球。"
    assert tr.translate("Here's Rush.")[0] == "拉什持球。"
    assert tr.translate("O'Neill's check-in")[0] == "奥尼尔替补上场。"
    assert tr.translate("MPs")[0] == "黄宗佳的"
    assert tr.translate("Fourteen foul.")[0] == "全队第4次犯规。"
    assert llm_calls[0] == 0

    # Custom MyCareer name consistently enforced on LLM output
    zh_blk, _, _ = tr.translate("And the rejection by MP!")
    assert zh_blk == "黄宗佳完成暴力封盖！"
    assert llm_calls[0] == 1

    # Smart DryStemCache auto-heal: poisoned "MPs"->"秒" and "By 16"->"还剩16秒" heal in 0ms with 0 ASR/LLM calls!
    cache = DryStemCache(tmp_path / "smart_heal.sqlite3")
    pcm_mps = _pcm16_48k_tone(310.0, 0.55, amp=0.55)
    pcm_by16 = _pcm16_48k_tone(420.0, 0.55, amp=0.55)
    for raw_pcm, old_en, old_zh in (
        (pcm_mps, "MPs", "秒"),
        (pcm_by16, "By 16", "还剩16秒"),
    ):
        arr16, _ = resample_mono_to_16k(
            np.frombuffer(raw_pcm, dtype="<i2").astype(np.float32) / 32768.0, 48000
        )
        eh, nh = compute_dry_stem_hashes(arr16)
        cache.store(eh, nh, "commentary", 550, old_en, old_zh)

    asr = _CountingAsr(["SHOULD_NOT_RUN"])
    mock_tr = _CountingTranslator({})
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_pa_channel=True, enable_dry_stem_cache=True),
        recognizer=asr,
        translator=mock_tr,
        glossary=g,
        cache=cache,
    )
    events: list[SubtitleEvent] = []
    proc.start(on_subtitle=events.append)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 801, 48000, pcm_mps)
    proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 802, 48000, pcm_by16)

    deadline = time.monotonic() + 2.0
    while len(events) < 2 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert [e.translation for e in events] == ["黄宗佳的", "领先16分。"]
    assert asr.calls == 0
    assert mock_tr.calls == 0
    proc.stop(drain=True)
    cache.close()


def test_hybrid_arbiter_dual_channel_and_xaudio2_priority() -> None:
    arb = HybridArbiter(hold_seconds=2.5)
    t = 10.0

    # PA/DJ fingerprint hit must NOT suppress COMMENTARY XAudio2 or LIVE_ASR
    pa_fp = SubtitleEvent(
        utterance_id=1,
        original="Defense!",
        translation="防守！",
        provider=ProviderKind.FINGERPRINT,
        channel=SubtitleChannel.PA_DJ,
        created_at=t,
    )
    comm_x2 = SubtitleEvent(
        utterance_id=2,
        original="Kobe drives baseline.",
        translation="科比沿底线突破。",
        provider=ProviderKind.XAUDIO2_DRY,
        channel=SubtitleChannel.COMMENTARY,
        created_at=t + 0.1,
    )
    comm_wasapi = SubtitleEvent(
        utterance_id=3,
        original="Kobe drives baseline.",
        translation="科比突破底线。",
        provider=ProviderKind.LIVE_ASR,
        channel=SubtitleChannel.COMMENTARY,
        created_at=t + 0.2,
    )

    assert arb.accept(pa_fp) is True
    assert arb.accept(comm_x2) is True
    # XAUDIO2_DRY suppresses duplicate WASAPI LIVE_ASR within hold window
    assert arb.accept(comm_wasapi) is False


def test_web_overlay_routes_pa_channel_and_respects_toggle() -> None:
    import json
    import queue

    cfg = HudConfig(show_pa_hud=True)
    srv = WebOverlayServer(cfg)
    q: queue.Queue[str] = queue.Queue(maxsize=8)
    srv._clients.add(q)

    srv.publish(
        SubtitleEvent(
            utterance_id=10,
            original="Three pointer!",
            translation="三分命中！",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.PA_DJ,
            metrics=LatencyMetrics(total_ms=180),
        )
    )
    payload = json.loads(q.get_nowait())
    assert payload["channel"] == "pa"
    assert payload["provider"] == "xaudio2_dry"
    assert payload["primary"] == "三分命中！"

    cfg.show_pa_hud = False
    srv.publish(
        SubtitleEvent(
            utterance_id=11,
            original="Foul on number 8!",
            translation="8号球员犯规！",
            provider=ProviderKind.XAUDIO2_DRY,
            channel=SubtitleChannel.PA_DJ,
        )
    )
    assert q.empty()


def test_dry_stem_stale_drop_smart_eviction_and_timeout_hint() -> None:
    """DryStemSessionProcessor must drop stale backlog, evict oldest PA before live commentary, and report timeouts."""
    from nba2k_subtitles.config import AppConfig

    statuses: list[str] = []
    events: list[SubtitleEvent] = []
    glossary = NbaGlossary(AppConfig().resolved_glossary_path())

    class _SlowTimeoutTranslator:
        def __init__(self) -> None:
            self.calls = 0

        def translate(self, english_text: str) -> tuple[str, float, bool]:
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.18)
                raise TimeoutError("The read operation timed out")
            return f"译:{english_text}", 10.0, False

        def close(self) -> None:
            pass

    rec = _CountingAsr(["First timeout clip", "Old stale clip", "Fresh live clip"])
    tr = _SlowTimeoutTranslator()
    proc = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_dry_stem_cache=False),
        recognizer=rec,
        translator=tr,
        glossary=glossary,
        cache=None,
        stale_drop_ms=100,
        max_queue_size=3,
    )
    proc.start(on_subtitle=events.append, on_status=statuses.append)
    try:
        # Clip 1 starts translating and blocks 180ms then raises TimeoutError
        tone = _pcm16_48k_tone(420.0, 0.5)
        proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 1, 48000, tone, now=1.0)
        time.sleep(0.03)
        # Clip 2 arrives while Clip 1 is blocked; by the time Clip 1 finishes (>150ms), Clip 2 is stale (>100ms)!
        proc.handle_packet(MSG_AUDIO_CHUNK, CH_PA_DJ, FLAG_EOS, 2, 48000, tone, now=1.03)
        time.sleep(0.24)
        # Clip 3 arrives fresh after timeout clears -> must succeed immediately without snowball lag!
        proc.handle_packet(MSG_AUDIO_CHUNK, CH_COMMENTARY, FLAG_EOS, 3, 48000, tone, now=1.30)
        time.sleep(0.12)
    finally:
        proc.stop(drain=True)

    assert proc.dropped_stale >= 1
    assert any("翻译超时" in s and "GPU" in s for s in statuses)
    assert len(events) == 1
    assert events[0].channel == SubtitleChannel.COMMENTARY

    # Verify smart overflow eviction drops oldest PA_DJ before live commentary when queue is full.
    proc2 = DryStemSessionProcessor(
        audio_config=AudioConfig(enable_dry_stem_cache=False),
        recognizer=rec,
        translator=tr,
        glossary=glossary,
        cache=None,
        stale_drop_ms=5000,
        max_queue_size=2,
    )
    sample_16k = np.full(8000, 0.2, dtype=np.float32)
    with proc2._lock:
        proc2._enqueue_job_locked(10, SubtitleChannel.COMMENTARY, sample_16k, False, 1.0)
        proc2._enqueue_job_locked(11, SubtitleChannel.PA_DJ, sample_16k, False, 1.1)
        # Third job overflows max_queue_size=2 -> MUST evict PA_DJ (voice 11), keeping both COMMENTARY jobs!
        proc2._enqueue_job_locked(12, SubtitleChannel.COMMENTARY, sample_16k, False, 1.2)
    assert proc2.dropped_overflow == 1
    remaining_ids = [j.voice_id for j in proc2._pending_jobs]
    assert remaining_ids == [10, 12]

