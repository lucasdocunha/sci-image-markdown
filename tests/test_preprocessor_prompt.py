"""
Unit tests for the configurable user prompt, panel-count hint, and context/caption composition.
"""

from PIL import Image

from src.data.preprocessor import DEFAULT_USER_PROMPT, build_user_prompt, format_qwen_vl_conversation


def _user_text(messages):
    return messages[1]["content"][1]["text"]


def test_without_hint_returns_base():
    assert build_user_prompt("Extract.", None, "Has {n} panel(s).") == "Extract."
    assert build_user_prompt("Extract.", 0, "Has {n} panel(s).") == "Extract."
    assert build_user_prompt("Extract.", 2, None) == "Extract."


def test_hint_is_appended_with_the_panel_count():
    assert build_user_prompt("Extract.", 1, "Has {n} panel(s).") == "Extract. Has 1 panel(s)."


def test_user_prompt_reaches_the_message():
    messages = format_qwen_vl_conversation(Image.new("RGB", (8, 8)), user_prompt="X")
    assert _user_text(messages) == "X"


def test_default_user_prompt_is_unchanged():
    messages = format_qwen_vl_conversation(Image.new("RGB", (8, 8)))
    assert _user_text(messages) == DEFAULT_USER_PROMPT
    assert DEFAULT_USER_PROMPT.endswith("extract a separate table for each panel.")


def test_user_prompt_combines_with_context_and_caption():
    img = Image.new("RGB", (8, 8))
    prompt = build_user_prompt("Extract.", 2, "Has {n} panel(s).")

    msgs_ctx = format_qwen_vl_conversation(img, user_prompt=prompt, context="- Domain: ALD", caption="Ignored")
    text_ctx = _user_text(msgs_ctx)
    assert text_ctx.startswith("Extract. Has 2 panel(s).")
    assert "\n\nContext:\n- Domain: ALD" in text_ctx
    assert "Figure Caption:" not in text_ctx

    msgs_cap = format_qwen_vl_conversation(img, user_prompt=prompt, caption="Fig 1 caption")
    text_cap = _user_text(msgs_cap)
    assert text_cap.startswith("Extract. Has 2 panel(s).")
    assert "\n\nFigure Caption: Fig 1 caption" in text_cap
