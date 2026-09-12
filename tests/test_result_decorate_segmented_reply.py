"""分段回复（ResultDecorateStage）拆分规则测试。

重点：真实换行也作为分段边界——LLM 的多行回复应拆成多条消息，
而不是整段挤在同一条里。同时验证原有的正则/分段词/过滤规则行为不变。
"""

import asyncio

from astrbot.core.pipeline.result_decorate.stage import ResultDecorateStage


def _make_stage(segmented_overrides: dict | None = None) -> ResultDecorateStage:
    segmented = {
        "enable": True,
        "only_llm_result": True,
        "interval_method": "random",
        "interval": "1.5,3.5",
        "log_base": 2.6,
        "words_count_threshold": 150,
        "split_mode": "regex",
        "regex": r".*?[。？！~…]+|.+$",
        "split_words": ["。", "？", "！", "~", "…"],
        "content_cleanup_rule": "",
    }
    segmented.update(segmented_overrides or {})
    config = {
        "platform_settings": {
            "reply_prefix": "",
            "reply_with_mention": False,
            "reply_with_quote": False,
            "forward_threshold": 1500,
            "segmented_reply": segmented,
        },
        "t2i_word_threshold": 150,
        "t2i_strategy": "local",
        "t2i_active_template": "default.html",
        "provider_tts_settings": {"trigger_probability": 0},
        "content_safety": {"also_use_in_response": False},
        "provider_settings": {"display_reasoning_text": False},
    }

    class _StubCtx:
        pass

    ctx = _StubCtx()
    ctx.astrbot_config = config

    stage = ResultDecorateStage()
    asyncio.run(stage.initialize(ctx))
    return stage


def test_regex_mode_splits_multiline_text_without_punctuation():
    stage = _make_stage()
    text = "老复活就是输出不够\n留好爆发等它掉到一半\n收不掉就先去刷装备"
    segments = stage._clean_segments(stage._split_text_by_regex(text))
    assert segments == ["老复活就是输出不够", "留好爆发等它掉到一半", "收不掉就先去刷装备"]


def test_regex_mode_splits_punctuation_and_newline_mixed():
    stage = _make_stage()
    text = "先集火治疗。队伍配置要带驱散\nBOSS狂暴前留大招"
    segments = stage._clean_segments(stage._split_text_by_regex(text))
    assert segments == ["先集火治疗。", "队伍配置要带驱散", "BOSS狂暴前留大招"]


def test_regex_mode_single_line_punctuation_unchanged():
    stage = _make_stage()
    segments = stage._clean_segments(stage._split_text_by_regex("你好。再见！"))
    assert segments == ["你好。", "再见！"]


def test_words_mode_also_splits_on_newline():
    stage = _make_stage({"split_mode": "words"})
    segments = stage._clean_segments(stage._split_text_by_words("第一句。第二句\n第三句"))
    assert segments == ["第一句", "第二句", "第三句"]


def test_cleanup_rule_applies_per_line():
    stage = _make_stage({"content_cleanup_rule": r"隐藏"})
    segments = stage._clean_segments(stage._split_text_by_regex("隐藏内容\n可见内容"))
    assert segments == ["内容", "可见内容"]


def test_empty_lines_are_dropped():
    stage = _make_stage()
    segments = stage._clean_segments(stage._split_text_by_regex("第一行\n\n\n第二行"))
    assert segments == ["第一行", "第二行"]
