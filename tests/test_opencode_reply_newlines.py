"""OpenCode 回复中字面 ``\\n`` 转义序列的清洗测试。

IM 渠道按真实换行拆分消息；模型偶尔把换行写成两个可见字符（反斜杠 + n），
导致用户看到原始的 "\\n" 且无法拆成多条。这里验证清洗函数的保守规则：
代码围栏、``\\\\n`` 转义反斜杠和 Windows 路径一类的 ``\\n``+字母序列不动。
"""

from unittest.mock import MagicMock

import pytest

from astrbot.core.agent.runners.opencode.constants import OPENCODE_REPLY_FORMAT_RULE
from astrbot.core.agent.runners.opencode.opencode_agent_runner import (
    OpencodeAgentRunner,
    _literal_escapes_to_newlines,
)


def test_converts_literal_newline_between_text():
    assert (
        _literal_escapes_to_newlines("老复活就是输出不够\\n留好爆发等它掉到一半")
        == "老复活就是输出不够\n留好爆发等它掉到一半"
    )


def test_converts_multiple_literal_newlines():
    text = "老复活就是输出不够 半血前它回血比你打血快\\n留好爆发等它掉到一半\\n收不掉就先去刷装备"
    expected = "老复活就是输出不够 半血前它回血比你打血快\n留好爆发等它掉到一半\n收不掉就先去刷装备"
    assert _literal_escapes_to_newlines(text) == expected


def test_converts_literal_crlf_into_single_newline():
    assert _literal_escapes_to_newlines("第一句\\r\\n第二句") == "第一句\n第二句"


def test_converts_trailing_literal_newline():
    assert _literal_escapes_to_newlines("到这一句为止\\n") == "到这一句为止\n"


def test_keeps_fenced_code_block_verbatim():
    text = "说明如下\n```python\ns = \"a\\nb\"\n```\n补充\\n完"
    expected = "说明如下\n```python\ns = \"a\\nb\"\n```\n补充\n完"
    assert _literal_escapes_to_newlines(text) == expected


def test_keeps_unclosed_fence_verbatim():
    text = "```\\n没有闭合围栏"
    assert _literal_escapes_to_newlines(text) == text


def test_keeps_escaped_backslash_n():
    text = "正则里 \\\\n 才匹配换行"
    assert _literal_escapes_to_newlines(text) == text


def test_keeps_newline_followed_by_letter():
    assert _literal_escapes_to_newlines("解压到 C:\\newfolder 即可") == (
        "解压到 C:\\newfolder 即可"
    )
    assert _literal_escapes_to_newlines("见 \\note 附件") == "见 \\note 附件"


def test_plain_text_without_backslash_untouched():
    text = "普通回复第一行\n普通回复第二行"
    assert _literal_escapes_to_newlines(text) == text


@pytest.mark.asyncio
async def test_system_prompt_appends_format_rule():
    runner = OpencodeAgentRunner()
    request = MagicMock()
    request.system_prompt = "你是攻略组机器人"
    await runner.reset(
        request=request,
        run_context=MagicMock(),
        agent_hooks=MagicMock(),
        provider_config={},
    )

    system = runner._system_prompt_with_format_rule()
    assert system.startswith("你是攻略组机器人")
    assert OPENCODE_REPLY_FORMAT_RULE in system


@pytest.mark.asyncio
async def test_system_prompt_format_rule_alone_when_persona_empty():
    runner = OpencodeAgentRunner()
    request = MagicMock()
    request.system_prompt = ""
    await runner.reset(
        request=request,
        run_context=MagicMock(),
        agent_hooks=MagicMock(),
        provider_config={},
    )

    assert runner._system_prompt_with_format_rule() == OPENCODE_REPLY_FORMAT_RULE
