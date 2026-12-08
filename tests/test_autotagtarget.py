import unittest
import warnings
from pathlib import Path

import pandas as pd

from AutotagTarget import (
    Convert_question_mark,
    GetSPO,
    GetTarget,
    Getans,
    get_lable,
    get_target,
    to_template_code,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "LCQUAD.xlsx"

# 查詢 repo EndtoEnd.py 中 SVM 輸出所對應的 LC-QuAD 模板清單。
QUERY_PHASE_LCQUAD_TEMPLATES = [
    "A", "AA", "AAB", "AB", "AC", "B", "BB", "BBB", "BBC", "BBc",
    "BbC", "Bbb", "Bbc", "D", "aBC", "aC", "abc", "ac", "bC", "bbc", "bc",
]


class AutoTagTargetTests(unittest.TestCase):
    def test_get_target_derives_label_column_without_mutating_input(self):
        source = pd.DataFrame({"query": ["SELECT DISTINCT ?x WHERE { <s> <p> ?x . }"]})

        result = GetTarget(source)

        self.assertNotIn("lable", source.columns)
        self.assertEqual(result["lable"].iloc[0], ["A"])

    def test_convert_question_mark_uses_selected_answer_variable(self):
        df = pd.DataFrame({"query": ["SELECT DISTINCT ?city WHERE { ?country <p> ?city . }"]})

        normalized = Convert_question_mark(["?country", "P", "?city"], df, 0)

        self.assertEqual(normalized, ["?x", "P", "?ans"])

    def test_unknown_patterns_raise_by_default(self):
        with self.assertRaises(ValueError):
            get_target(["?ans", "UNKNOWN", "O"])

    def test_unknown_patterns_can_be_skipped_with_warning(self):
        with self.assertWarns(UserWarning):
            self.assertEqual(get_target(["?ans", "UNKNOWN", "O"], strict=False), [])

    def test_get_spo_removes_trailing_periods(self):
        self.assertEqual(GetSPO("<s> <p> ?ans."), ["S", "P", "?ans"])

    def test_get_spo_removes_leading_periods(self):
        # LC-QuAD 有 ". ?uri" 寫成 ".?uri" 的查詢，不能變成另一個變數。
        self.assertEqual(
            GetSPO("?uri <p> <o> .?uri <q> <r>"),
            ["?uri", "P", "O", "?uri", "P", "O"],
        )


class PositionalLabelTests(unittest.TestCase):
    """論文 Fig. 6 / Fig. 8 與碩論表 3.1-6 ~ 3.1-8 的例子。"""

    def assertLabels(self, triple_types, expected):
        self.assertEqual("".join(get_lable(list(triple_types))), expected)

    def test_paper_examples(self):
        # (?ans,P,?x)(?x,P,O)(S,P,?ans) -> C, b, A -> AfJ
        self.assertLabels("CbA", "AfJ")
        self.assertLabels("bbc", "bfj")
        self.assertLabels("BBB", "BFI")
        self.assertLabels("AAB", "AEI")
        self.assertLabels("BbC", "BfJ")
        self.assertLabels("Bbc", "Bfj")
        self.assertLabels("aBC", "aFJ")
        self.assertLabels("abc", "afj")

    def test_two_triple_examples(self):
        self.assertLabels("AA", "AE")
        self.assertLabels("AB", "AF")
        self.assertLabels("BB", "BF")
        self.assertLabels("ac", "ag")
        self.assertLabels("Cb", "bG")
        self.assertLabels("cb", "bg")

    def test_order_of_triples_in_query_does_not_matter(self):
        self.assertEqual(get_lable(["B", "A", "A"]), get_lable(["A", "A", "B"]))

    def test_get_lable_does_not_mutate_input(self):
        labels = ["A", "A", "B"]

        get_lable(labels)

        self.assertEqual(labels, ["A", "A", "B"])

    def test_empty_label_is_d(self):
        self.assertEqual(get_lable([]), ["d"])

    def test_more_than_three_triples_warns_and_keeps_first_three(self):
        with self.assertWarns(UserWarning):
            self.assertLabels("bcBb", "Bfi")

    def test_to_template_code_matches_query_phase(self):
        self.assertEqual(to_template_code(["A", "f", "J"]), "AbC")
        self.assertEqual(to_template_code(["B", "F", "I"]), "BBB")
        self.assertEqual(to_template_code(["d"]), "")


class GetansTests(unittest.TestCase):
    def test_plain_select(self):
        self.assertEqual(Getans("SELECT DISTINCT ?uri WHERE { ?uri <p> ?x }"), "?uri")

    def test_count_select(self):
        # 205ce0d 的回歸：以前會回傳 'COUNT(?uri'。
        self.assertEqual(Getans("SELECT DISTINCT COUNT(?uri) WHERE { ?x <p> ?uri }"), "?uri")

    def test_count_with_alias_and_distinct(self):
        self.assertEqual(Getans("SELECT (COUNT(DISTINCT ?uri) AS ?c) WHERE { ?x <p> ?uri }"), "?uri")

    def test_ask_has_no_answer_variable(self):
        self.assertIsNone(Getans("ASK WHERE { <s> <p> <o> }"))

    def test_count_with_two_variables_keeps_intermediate_as_x(self):
        query = "SELECT DISTINCT COUNT(?uri) WHERE { ?x <p> <o> . ?x <q> ?uri . }"
        df = pd.DataFrame({"query": [query]})

        result = GetTarget(df)

        # (?x,P,O)(?x,P,?ans) -> b, c -> bg；若 ?x 被當成答案會變成 BC -> BG。
        self.assertEqual(result["lable"].iloc[0], ["b", "g"])


@unittest.skipUnless(DATA_PATH.exists(), "Data/LCQUAD.xlsx 不存在")
class LCQuADLabelSpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.labels = GetTarget(pd.read_excel(DATA_PATH, sheet_name="LCQUAD"))["lable"].tolist()

    def test_produces_fourteen_sub_labels(self):
        sub_labels = {label for labels in self.labels for label in labels}
        self.assertEqual(len(sub_labels), 14)

    def test_combinations_match_query_phase_templates(self):
        templates = {to_template_code(labels) for labels in self.labels}
        self.assertEqual(templates, set(QUERY_PHASE_LCQUAD_TEMPLATES))


if __name__ == "__main__":
    unittest.main()
