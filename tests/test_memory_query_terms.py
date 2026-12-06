"""共享查询构造：线上 FTS 与评测 FTS 必须走同一条路径（长期记忆 F #1/#2）。

这些用例只测构造出来的词项／表达式与覆盖率口径本身，不碰数据库：
一条代码路径同时被 ``memory/store.py`` 与 ``memory/evaluation.py`` 使用，
所以这里锁定的就是"线上与评测一致"。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory.query import (  # noqa: E402
    coverage,
    fts_match_expression,
    fts_terms,
    normalize_for_coverage,
    query_segments,
)


class QuerySegmentsTests(unittest.TestCase):
    def test_whole_sentence_chinese_is_split_on_whitespace_only(self) -> None:
        self.assertEqual(
            query_segments("山茶花用的 MC 服务端版本是什么？"),
            ("山茶花用的", "MC", "服务端版本是什么？"),
        )

    def test_blank_query_has_no_segments(self) -> None:
        self.assertEqual(query_segments("   \n\t "), ())


class FtsTermTests(unittest.TestCase):
    def test_whole_sentence_chinese_becomes_overlapping_three_char_grams(self) -> None:
        match_terms, like_terms = fts_terms("服务端版本是什么")
        self.assertEqual(like_terms, ())
        # 没有空格的中文整句不得再被当成一个完整短语
        self.assertNotIn("服务端版本是什么", match_terms)
        self.assertEqual(match_terms[:3], ("服务端", "务端版", "端版本"))
        self.assertEqual(len(match_terms), len(set(match_terms)))
        self.assertTrue(all(len(term) == 3 for term in match_terms))

    def test_expression_is_or_of_quoted_grams_not_a_single_phrase(self) -> None:
        expression = fts_match_expression(fts_terms("山茶花的服务端版本")[0])
        self.assertIn(" OR ", expression)
        self.assertEqual(
            expression,
            '"山茶花" OR "茶花的" OR "花的服" OR "的服务" OR "服务端" OR "务端版" OR "端版本"',
        )

    def test_spaced_chinese_and_english_keep_each_word(self) -> None:
        match_terms, like_terms = fts_terms("深潜车队 DeepSeek 版本号")
        self.assertEqual(like_terms, ())
        self.assertIn("DeepSeek", match_terms, "英文词整词检索，不拆三元组")
        self.assertIn("版本号", match_terms)
        self.assertIn("深潜车", match_terms)

    def test_model_number_with_punctuation_stays_one_searchable_term(self) -> None:
        match_terms, like_terms = fts_terms("服务端是 1.21.1 吗")
        self.assertEqual(like_terms, ())
        self.assertIn("1.21.1", match_terms, "型号必须整段保留，标点参与 trigram")

    def test_two_char_token_goes_to_like_fallback_not_match(self) -> None:
        match_terms, like_terms = fts_terms("MC 服务端版本")
        self.assertEqual(like_terms, ("MC",))
        self.assertIn("服务端", match_terms)
        self.assertNotIn("MC", match_terms)

    def test_single_char_token_carries_no_signal_and_is_dropped(self) -> None:
        """单字（"吗"）走 LIKE '%吗%' 会把整个域都变成候选并给满分，必须丢弃。"""
        self.assertEqual(fts_terms("服务端是 1.21.1 吗"), (("服务端", "务端是", "1.21.1"), ()))


    def test_pure_punctuation_query_yields_nothing(self) -> None:
        self.assertEqual(fts_terms("？！。……"), ((), ()))
        self.assertEqual(fts_match_expression(()), "")

    def test_punctuation_only_segment_is_dropped(self) -> None:
        match_terms, like_terms = fts_terms("，。x")
        self.assertEqual(match_terms, ())
        self.assertEqual(like_terms, ())

    def test_double_quotes_cannot_break_the_match_expression(self) -> None:
        expression = fts_match_expression(fts_terms('ab"cd efgh')[0])
        self.assertEqual(expression.count('"') % 2, 0)
        self.assertIn('ab""cd', expression)

    def test_term_cap_keeps_terms_spread_over_the_whole_query(self) -> None:
        query = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯"
        capped, _ = fts_terms(query, max_terms=4)
        self.assertEqual(len(capped), 4)
        uncapped, _ = fts_terms(query)
        self.assertEqual(capped[0], uncapped[0], "截断必须保留句首词项")
        self.assertEqual(capped[-1], uncapped[-1], "截断必须保留句尾词项")
        self.assertGreater(len(uncapped), len(capped))


class CoverageTests(unittest.TestCase):
    def test_whole_sentence_chinese_coverage_is_not_zero(self) -> None:
        score = coverage("山茶花用的 MC 服务端版本是什么？", "山茶花那边的 MC 服务端是 1.21.1")
        self.assertGreaterEqual(score, 0.5)

    def test_unrelated_chinese_probe_scores_zero(self) -> None:
        self.assertEqual(coverage("群主的生日是哪天", "阿明喜欢喝冰美式加双份浓缩"), 0.0)

    def test_unrelated_probe_stays_below_the_gate(self) -> None:
        self.assertLess(coverage("云厂商是哪家", "今天群里讨论了新番更新"), 0.5)

    def test_coverage_is_punctuation_and_case_insensitive(self) -> None:
        self.assertEqual(coverage("1.21.1", "服务端是 1.21.1"), 1.0)
        self.assertEqual(coverage("DeepSeek，版本！", "deepseek 版本"), 1.0)
        # 中间插入一个"的"只该掉一个二元组，不是整句归零
        self.assertAlmostEqual(coverage("DeepSeek 版本", "deepseek 的版本"), 7 / 8)
        self.assertEqual(normalize_for_coverage("DeepSeek，版本！"), "deepseek版本")

    def test_empty_query_has_zero_coverage(self) -> None:
        self.assertEqual(coverage("", "阿明喜欢冰美式"), 0.0)
        self.assertEqual(coverage("？。", "阿明喜欢冰美式"), 0.0)


if __name__ == "__main__":
    unittest.main()
