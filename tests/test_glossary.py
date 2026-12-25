"""Tests for NBA glossary phonetic correction, catchphrases, and dynamic prompt hints."""

from pathlib import Path

from nba2k_subtitles.config import AppConfig, GlossaryConfig
from nba2k_subtitles.glossary import NbaGlossary, normalize_phrase


def _glossary(**kwargs) -> NbaGlossary:
    cfg = AppConfig()
    gcfg = GlossaryConfig(**kwargs)
    return NbaGlossary(cfg.resolved_glossary_path(), gcfg)


def test_phonetic_corrections_fix_common_asr_mistakes():
    g = _glossary()
    raw = "Yanis Antetokounpo with the eurostep and 1 over Wembenyama!"
    fixed = g.correct_asr_text(raw)
    assert "Giannis Antetokounmpo" in fixed
    assert "euro-step" in fixed
    assert "and-one" in fixed
    assert "Wembanyama" in fixed


def test_real_gameplay_phonetic_and_clock_corrections():
    g = _glossary()
    assert "Wembanyama" in g.correct_asr_text("Here's Wimon Yama.")
    assert "Alex Sarr" in g.correct_asr_text("their young big man Alex Zarr.")
    assert "Champagnie" in g.correct_asr_text("Rise to Champini.")
    assert "down low" in g.correct_asr_text("Download.")
    assert "1:44 left" in g.correct_asr_text("144 left in the third quarter.")


def test_instant_catchphrase_lookup():
    g = _glossary()
    assert g.lookup_catchphrase("BANG!") == "有了！一箭穿心！"
    assert g.lookup_catchphrase("From way downtown!") == "超远三分！"
    assert g.lookup_catchphrase("And one!!") == "2+1！加罚一次！"
    assert g.lookup_catchphrase("LeBron passes to the corner") is None


def test_dynamic_term_matching_only_injects_mentioned_entities():
    g = _glossary()
    hints = g.format_prompt_hints("Stephen Curry hits a step-back over the Lakers in the paint!")
    assert "Stephen Curry=斯蒂芬·库里" in hints
    assert "step-back=后撤步" in hints
    assert "Lakers=湖人" in hints
    assert "in the paint=禁区内" in hints
    # Unmentioned players must not bloat the prompt.
    assert "约基奇" not in hints
    assert "文班亚马" not in hints


def test_mycareer_custom_player_name_override():
    g = _glossary(mycareer_name_en="Lin", mycareer_name_zh="林书豪")
    hints = g.format_prompt_hints("Lin drives baseline for the reverse layup!")
    assert "Lin=林书豪" in hints
    assert "baseline=底线" in hints
    assert "reverse layup=反篮" in hints

    g.set_mycareer_name("Dragon", "阿龙")
    assert "Dragon=阿龙" in g.format_prompt_hints("Dragon pulls up from deep!")


def test_normalize_phrase():
    assert normalize_phrase("  From   Way Downtown!!! ") == "from way downtown"


def test_2003_04_season_roster_pack_and_hotwords_export(tmp_path: Path):
    from nba2k_subtitles.glossary import list_available_season_packs

    packs = dict(list_available_season_packs())
    assert "2003_04" in packs

    g = _glossary(season_packs=["2003_04"])
    assert "2003_04" in g.loaded_seasons
    assert "McGrady" in g.correct_asr_text("Mug Crady with the ball.")
    assert "and MP" in g.correct_asr_text("NMP throws it.")
    assert "Kellogg" in g.correct_asr_text("I'm Kevin Harlan alongside Kellwogging.")
    assert "David Aldridge" in g.correct_asr_text("and David Olders from the sideline.")

    hints = g.format_prompt_hints("Tracy McGrady drives past Carlos Boozer and Ilgauskas!")
    assert "Tracy McGrady=特雷西·麦克格雷迪" in hints
    assert "Carlos Boozer=卡洛斯·布泽尔" in hints
    assert "Ilgauskas=大Z" in hints

    hw_path = g.export_asr_hotwords(tmp_path / "hotwords.txt")
    content = hw_path.read_text(encoding="utf-8")
    assert "McGrady" in content
    assert "Ilgauskas" in content
    assert "Boozer" in content

