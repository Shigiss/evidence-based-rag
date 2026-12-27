import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence import Passage, PolicySearch, load_policies, minilm

CORPUS = Path(__file__).resolve().parents[1] / "policies.jsonl"


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.docs = load_policies(CORPUS)
        self.app = PolicySearch(self.docs)

    def test_exact_quote_and_source_line(self):
        question = "HOW LONG do we retain repair images?"
        result = self.app.ask(question)
        self.assertEqual(result.evidence.key, "RET-01")
        filename, line = result.evidence.source.split("#L")
        self.assertEqual(filename, CORPUS.name)
        source = json.loads(CORPUS.read_text(encoding="utf-8").splitlines()[int(line) - 1])
        self.assertEqual(result.evidence.text, source["text"])
        self.assertIn(f'"{source["text"]}"', result.render())

    def test_nearby_policies(self):
        for query, key in [
            ("How long are repair bills kept?", "RET-02"),
            ("How long are delivery photos retained?", "RET-03"),
            ("Who may authorize an overnight equipment return?", "OPS-01"),
            ("Who can approve a damaged equipment return?", "OPS-02"),
            ("How long is a rental quotation valid?", "QUO-01"),
            ("How long is a service quote valid?", "QUO-02"),
        ]:
            with self.subTest(query=query):
                self.assertEqual(self.app.ask(query).evidence.key, key)

    def test_unsupported_jurisdiction_has_same_top_hit_but_no_answer(self):
        result = self.app.ask("How long do we keep repair photos in Germany?")
        self.assertEqual(result.ranking[0][0], "RET-01")
        self.assertEqual(result.ranking, self.app.ask("How long do we keep repair photos?").ranking)
        self.assertEqual(result.reason, "uncovered terms")
        self.assertIsNone(result.evidence)
        self.assertNotIn("30 days", result.render())

    def test_conflicting_evidence_hidden_below_top_three(self):
        docs = self.docs + (Passage("ALT-01", "Keep repair photos for 95 days.", "extra#L1"),)
        app = PolicySearch(docs, lambda _: [0.98] + [0.7] * 6 + [0.01])
        result = app.ask("How long do we keep repair photos?")
        self.assertEqual(result.reason, "multiple policies match")
        self.assertIsNone(result.evidence)

    def test_insufficient_evidence(self):
        for query, reason in [
            ("", "too little detail"),
            ("Photos?", "too little detail"),
            ("How long do we keep photos?", "multiple policies match"),
            ("Who keeps rental vehicles?", "uncovered terms"),
            ("How long do we approve a damaged equipment return?", "missing duration"),
            ("Who may keep repair photos?", "missing role"),
        ]:
            with self.subTest(query=query):
                result = self.app.ask(query)
                self.assertEqual(result.reason, reason)
                self.assertIsNone(result.evidence)

    def test_wrapped_question_cannot_bypass_duration_check(self):
        docs = [Passage("RET-09", "Keep repair photos until the ticket closes.", "excerpt#L1")]
        for space in (" ", "  ", "\n", "\t"):
            with self.subTest(space=space):
                result = PolicySearch(docs).ask(f"How{space}long do we keep repair photos?")
                self.assertEqual(result.reason, "missing duration")
                self.assertIsNone(result.evidence)

    def test_wrapped_duration_keeps_verbatim_source(self):
        source = Passage("RET-09", "Keep repair photos for 30\ndays.", "excerpt#L1")
        result = PolicySearch([source]).ask("How long do we keep repair photos?")
        self.assertEqual(result.evidence, source)
        self.assertIn("30\ndays", result.render())

    def test_ranker_disagreement_tie_and_zero(self):
        for scores in ([0.2, 0.9], [0.9, 0.9], [0.0, -0.5]):
            with self.subTest(scores=scores):
                app = PolicySearch(self.docs[:2], lambda _: scores)
                self.assertEqual(app.ask("repair photos").reason, "inconclusive ranking")

    def test_malformed_scores_fail_loudly(self):
        for scores in ([], [float("nan")], [float("inf")]):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    PolicySearch(self.docs[:1], lambda _: scores).ask("repair photos")

    def test_corpus_validation(self):
        row = '{"id":"A-1","text":"Repair photos"}'
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            for raw in ("", "{}", "bad json", row + "\n" + row, '{"id":"B-1","text":""}'):
                with self.subTest(raw=raw):
                    path.write_text(raw, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_policies(path)

    def test_model_path_must_exist(self):
        with self.assertRaises(ValueError):
            minilm(self.docs, CORPUS)


if __name__ == "__main__":
    unittest.main()
