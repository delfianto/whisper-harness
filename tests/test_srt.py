from whisper_harness.models import Segment
from whisper_harness.postprocess import clean_text, filter_segments, is_hallucination
from whisper_harness.srt import fmt_timestamp, render_srt, wrap_text


def test_timestamp():
    assert fmt_timestamp(0) == "00:00:00,000"
    assert fmt_timestamp(3661.5) == "01:01:01,500"
    assert fmt_timestamp(-2) == "00:00:00,000"


def test_wrap_short():
    assert wrap_text("hello", 46) == ["hello"]


def test_wrap_two_lines():
    text = "aaaa bbbb cccc dddd eeee ffff gggg"
    lines = wrap_text(text, 14)
    assert len(lines) == 2
    assert " ".join(lines) == text


def test_render():
    body = render_srt([Segment(1.0, 2.0, "hello")])
    assert body.startswith("1\n00:00:01,000 --> 00:00:02,000\nhello")


def test_hallucination_loop():
    assert is_hallucination("え" * 40)
    assert not is_hallucination("ちょっと待って")


def test_hallucination_phrases():
    assert is_hallucination("ご視聴ありがとうございました")
    assert is_hallucination("Thanks for watching!")


def test_clean_text_cjk_spaces():
    assert clean_text("旅 館 に 行 く") == "旅館に行く"
    assert clean_text("hello  world .") == "hello world"


def test_filter_drops_empty_and_short():
    segs = [
        Segment(0.0, 0.05, "x"),
        Segment(1.0, 2.0, "  "),
        Segment(2.0, 3.0, "ok"),
    ]
    assert [s.text for s in filter_segments(segs)] == ["ok"]
