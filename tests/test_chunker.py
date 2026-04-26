"""Tests for the SRT chunker (pure-logic, no GPU/network).

Run: python -m unittest discover tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nb_subs import (  # noqa: E402
    MAX_CHARS,
    MAX_CHARS_PER_LINE,
    MAX_CPS,
    MAX_DUR,
    MAX_WORD_DUR,
    MIN_DUR,
    chunk,
    chunk_to_srt,
    collect_words,
    cues_to_srt,
    enforce_cps_and_min_dur,
    fmt_ts,
    merge_orphans,
    wrap_two_lines,
)


def _w(text: str, start: float, end: float) -> dict:
    return {"text": text, "start": start, "end": end}


def validate_cues(cues: list[dict]) -> dict[str, int]:
    counts = {"min_dur": 0, "max_dur": 0, "max_cps": 0, "max_line": 0}
    for c in cues:
        dur = c["end"] - c["start"]
        chars = len(c["text"])
        cps = chars / max(dur, 0.01)
        if dur < MIN_DUR:
            counts["min_dur"] += 1
        if dur > MAX_DUR:
            counts["max_dur"] += 1
        if cps > MAX_CPS:
            counts["max_cps"] += 1
        if any(len(line) > MAX_CHARS_PER_LINE for line in wrap_two_lines(c["text"]).splitlines()):
            counts["max_line"] += 1
    return counts


class TestFmtTs(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(fmt_ts(0.0), "00:00:00,000")

    def test_subsecond(self):
        self.assertEqual(fmt_ts(1.5), "00:00:01,500")

    def test_minute_boundary(self):
        self.assertEqual(fmt_ts(60.0), "00:01:00,000")

    def test_hour_boundary(self):
        self.assertEqual(fmt_ts(3600.0), "01:00:00,000")

    def test_complex(self):
        self.assertEqual(fmt_ts(3661.234), "01:01:01,234")

    def test_negative_clamps_to_zero(self):
        self.assertEqual(fmt_ts(-5.0), "00:00:00,000")


class TestWrapTwoLines(unittest.TestCase):
    def test_short_passthrough(self):
        self.assertEqual(wrap_two_lines("hello world"), "hello world")

    def test_at_boundary_passthrough(self):
        text = "a" * MAX_CHARS_PER_LINE
        self.assertEqual(wrap_two_lines(text), text)

    def test_splits_into_two_balanced_lines(self):
        text = "the quick brown fox jumped over a lazy dog now"  # 46 chars
        out = wrap_two_lines(text)
        lines = out.split("\n")
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertLessEqual(len(line), MAX_CHARS_PER_LINE)

    def test_unsplittable_single_word_passthrough(self):
        text = "a" * 60  # no whitespace, can't split
        self.assertEqual(wrap_two_lines(text), text)

    def test_fallback_when_second_line_overflows(self):
        # Short word + 80-char word: total 83 chars > MAX_CHARS_PER_LINE,
        # but no split puts BOTH halves under MAX_CHARS_PER_LINE. Fallback
        # picks the split where line 1 fits; line 2 may still be long.
        text = "go " + "x" * 80
        out = wrap_two_lines(text)
        lines = out.split("\n")
        self.assertEqual(len(lines), 2)
        self.assertLessEqual(len(lines[0]), MAX_CHARS_PER_LINE)
        self.assertEqual(lines[0], "go")


class TestCollectWords(unittest.TestCase):
    def test_passthrough_aligned(self):
        segs = [{
            "start": 0.0,
            "end": 1.0,
            "words": [{"word": "hi", "start": 0.0, "end": 0.5}],
        }]
        out = collect_words(segs)
        self.assertEqual(out, [{"text": "hi", "start": 0.0, "end": 0.5}])

    def test_distributes_missing_timings(self):
        segs = [{
            "start": 0.0,
            "end": 1.0,
            "words": [{"word": "a"}, {"word": "b"}],
        }]
        out = collect_words(segs)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0]["start"], 0.0)
        self.assertAlmostEqual(out[0]["end"], 0.5)
        self.assertAlmostEqual(out[1]["start"], 0.5)
        self.assertAlmostEqual(out[1]["end"], 1.0)

    def test_clamps_long_word_durations(self):
        # Aligned word reporting 5s duration should clamp to MAX_WORD_DUR.
        segs = [{
            "start": 0.0,
            "end": 5.0,
            "words": [{"word": "x", "start": 0.0, "end": 5.0}],
        }]
        out = collect_words(segs)
        self.assertAlmostEqual(out[0]["end"] - out[0]["start"], MAX_WORD_DUR)

    def test_filters_blank_words(self):
        segs = [{
            "start": 0.0,
            "end": 1.0,
            "words": [
                {"word": "real", "start": 0.0, "end": 0.4},
                {"word": "  ", "start": 0.4, "end": 0.5},
                {"word": "word", "start": 0.5, "end": 1.0},
            ],
        }]
        out = collect_words(segs)
        self.assertEqual([w["text"] for w in out], ["real", "word"])


class TestChunk(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(chunk([]), [])

    def test_single_cue(self):
        words = [_w("hello", 0.0, 0.5), _w("world", 0.5, 1.0)]
        cues = chunk(words)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0]["text"], "hello world")

    def test_breaks_on_sentence_end(self):
        words = [_w("Hi.", 0.0, 0.3), _w("Yes", 0.4, 0.7)]
        cues = chunk(words)
        self.assertEqual(len(cues), 2)
        self.assertTrue(cues[0]["text"].endswith("."))

    def test_breaks_on_long_pause(self):
        # 0.9s pause exceeds PAUSE_BREAK (0.7s).
        words = [_w("first", 0.0, 0.5), _w("second", 1.4, 1.9)]
        cues = chunk(words)
        self.assertEqual(len(cues), 2)

    def test_breaks_on_max_dur(self):
        # 8 short words, 1.0s apart, 0.4s each. Pauses 0.6s (under PAUSE_BREAK).
        # By word 7, total duration crosses MAX_DUR (6.0s).
        words = [_w("foo", i * 1.0, i * 1.0 + 0.4) for i in range(8)]
        cues = chunk(words)
        self.assertGreaterEqual(len(cues), 2)
        for c in cues:
            self.assertLessEqual(c["end"] - c["start"], MAX_DUR + 1e-6)

    def test_breaks_on_high_cps(self):
        # 10-char words 0.1s apart -> ~100 CPS, far above MAX_CPS (17).
        words = [_w("abcdefghij", i * 0.1, i * 0.1 + 0.05) for i in range(5)]
        cues = chunk(words)
        self.assertGreaterEqual(len(cues), 2)

    def test_keeps_cues_within_max_chars(self):
        # General sanity: long input stream, every cue stays within MAX_CHARS.
        words = [_w("foo", i * 0.4, i * 0.4 + 0.2) for i in range(50)]
        cues = chunk(words)
        self.assertGreater(len(cues), 1)
        for c in cues:
            self.assertLessEqual(len(c["text"]), MAX_CHARS)


class TestMergeOrphans(unittest.TestCase):
    def test_merges_short_into_prev(self):
        cues = [
            {"text": "hello there", "start": 0.0, "end": 1.5},
            {"text": "yes", "start": 1.6, "end": 1.9},  # 0.3s, below MIN_DUR
        ]
        out = merge_orphans(cues)
        self.assertEqual(len(out), 1)
        self.assertIn("yes", out[0]["text"])

    def test_keeps_when_merge_would_overflow(self):
        # 82 + 1 + 3 = 86 chars > MAX_CHARS (84) -> merge rejected, both kept.
        cues = [
            {"text": "x" * 82, "start": 0.0, "end": 2.0},
            {"text": "yes", "start": 2.1, "end": 2.4},
        ]
        out = merge_orphans(cues)
        self.assertEqual(len(out), 2)

    def test_merges_short_first_cue_into_next(self):
        # Orphan is the first cue (no prev to merge into) -> merges into next.
        cues = [
            {"text": "yes", "start": 0.0, "end": 0.3},  # 0.3s, below MIN_DUR
            {"text": "hello there", "start": 0.4, "end": 1.9},
        ]
        out = merge_orphans(cues)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["text"].startswith("yes"))
        self.assertAlmostEqual(out[0]["start"], 0.0)
        self.assertAlmostEqual(out[0]["end"], 1.9)


class TestEnforceCpsAndMinDur(unittest.TestCase):
    def test_extends_short_cue(self):
        cues = [{"text": "hi", "start": 0.0, "end": 0.3}]
        out = enforce_cps_and_min_dur(cues)
        self.assertGreaterEqual(out[0]["end"] - out[0]["start"], MIN_DUR)

    def test_clamps_to_next_start(self):
        # Short cue with another cue starting 0.4s later -> clamp to 0.35 max.
        cues = [
            {"text": "hi", "start": 0.0, "end": 0.2},
            {"text": "next", "start": 0.4, "end": 1.5},
        ]
        out = enforce_cps_and_min_dur(cues)
        self.assertLessEqual(out[0]["end"], 0.35 + 1e-6)

    def test_stretches_high_cps_cue(self):
        # 50 chars over 1.0s = 50 CPS, well above MAX_CPS (17). Duration is
        # already past MIN_DUR, so the only fix is stretching for CPS. Final
        # cue at +10s leaves room. Target dur = 50/17 ≈ 2.94s.
        cues = [
            {"text": "x" * 50, "start": 0.0, "end": 1.0},
            {"text": "next", "start": 10.0, "end": 11.0},
        ]
        out = enforce_cps_and_min_dur(cues)
        new_dur = out[0]["end"] - out[0]["start"]
        self.assertGreater(new_dur, 1.0)
        # CPS now within (or essentially at) MAX_CPS.
        self.assertLessEqual(50 / new_dur, MAX_CPS + 1e-6)


class TestValidateCues(unittest.TestCase):
    def test_clean(self):
        cues = [{"text": "hello world", "start": 0.0, "end": 2.0}]
        self.assertEqual(
            validate_cues(cues),
            {"min_dur": 0, "max_dur": 0, "max_cps": 0, "max_line": 0},
        )

    def test_flags_short_cue(self):
        cues = [{"text": "hi", "start": 0.0, "end": 0.3}]
        self.assertEqual(validate_cues(cues)["min_dur"], 1)

    def test_flags_long_cue(self):
        cues = [{"text": "x", "start": 0.0, "end": MAX_DUR + 1.0}]
        self.assertEqual(validate_cues(cues)["max_dur"], 1)

    def test_flags_high_cps(self):
        cues = [{"text": "x" * 200, "start": 0.0, "end": 1.0}]
        self.assertEqual(validate_cues(cues)["max_cps"], 1)

    def test_flags_oversize_line(self):
        # 60-char single token can't be wrapped: stays one long line and
        # trips the max_line counter. Long duration keeps min/max/cps clean.
        cues = [{"text": "x" * 60, "start": 0.0, "end": 5.0}]
        self.assertEqual(validate_cues(cues)["max_line"], 1)


class TestCuesToSrt(unittest.TestCase):
    def test_single_cue_format(self):
        cues = [{"text": "hello world", "start": 0.0, "end": 1.5}]
        srt = cues_to_srt(cues)
        self.assertEqual(
            srt,
            "1\n00:00:00,000 --> 00:00:01,500\nhello world\n",
        )

    def test_multi_cue_blank_line_separator(self):
        cues = [
            {"text": "first", "start": 0.0, "end": 1.0},
            {"text": "second", "start": 1.0, "end": 2.0},
        ]
        srt = cues_to_srt(cues)
        # Two cue blocks joined by a blank line; index increments.
        self.assertIn("\n\n2\n", srt)
        self.assertTrue(srt.startswith("1\n"))

    def test_long_text_is_wrapped(self):
        # Forces wrap_two_lines into the cue body (>MAX_CHARS_PER_LINE).
        text = "the quick brown fox jumped over a lazy dog now"  # 46 chars
        cues = [{"text": text, "start": 0.0, "end": 3.0}]
        srt = cues_to_srt(cues)
        # Body lines (after the timestamp line) must be split.
        body = srt.split("\n", 2)[2]
        self.assertIn("\n", body.rstrip("\n"))


class TestChunkToSrtPipeline(unittest.TestCase):
    def test_end_to_end(self):
        # Two sentences, both already past MIN_DUR so the orphan merger
        # leaves them split. Sentence-end punctuation forces the cue break.
        segs = [{
            "start": 0.0,
            "end": 4.0,
            "words": [
                {"word": "Hei.", "start": 0.0, "end": 0.9},
                {"word": "Hvordan", "start": 1.0, "end": 1.5},
                {"word": "går", "start": 1.5, "end": 1.8},
                {"word": "det", "start": 1.8, "end": 2.0},
                {"word": "fint.", "start": 2.0, "end": 2.5},
            ],
        }]
        srt, cues = chunk_to_srt(segs)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]["text"], "Hei.")
        self.assertTrue(cues[1]["text"].endswith("."))
        # SRT has two indexed blocks separated by a blank line.
        self.assertTrue(srt.startswith("1\n"))
        self.assertIn("\n\n2\n", srt)
        # No cue exceeds the soft limits the chunker can enforce.
        violations = validate_cues(cues)
        self.assertEqual(violations["max_dur"], 0)
        self.assertEqual(violations["max_line"], 0)


if __name__ == "__main__":
    unittest.main()
