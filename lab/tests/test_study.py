"""Audit the public study without needing private images or camera access."""

import json
import unittest
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[2] / "docs/study"


def read(name):
    return json.loads((STUDY / f"{name}.json").read_text())


class StudyTests(unittest.TestCase):
    def test_aggregate_metrics(self):
        web = read("browser")
        for filename in ["evaluation", "browser", "historical", "hog", "cnn"]:
            record = read(filename)
            assert record["classes"] == web["classes"]
            assert record["counts"] == web["counts"]
            for method, stats in record["results"].items():
                with self.subTest(method=method):
                    matrix = np.array(stats["confusion_last_column_abstain"])
                    assert matrix.shape == (7, 8)
                    assert (matrix >= 0).all()
                    support = matrix.sum(axis=1)
                    assert support.tolist() == [491, 55, 528, 879, 594, 416, 626]
                    hits = matrix.diagonal()
                    assert stats["correct"] == hits.sum()
                    np.testing.assert_allclose(
                        stats["accuracy_including_abstentions"], hits.sum() / 3589
                    )
                    np.testing.assert_allclose(stats["coverage"], 1 - matrix[:, 7].sum() / 3589)
                    np.testing.assert_allclose(stats["recall"], hits / support)
                    f1 = 2 * hits / (support + matrix.sum(axis=0)[:7])
                    np.testing.assert_allclose(stats["macro_f1_seven_classes"], f1.mean())

    def test_paired_browser_outcome(self):
        web = read("browser")
        earlier = web["results"]["shared_mini"]
        modern = web["results"]["shared_mobile"]

        def skips(m):
            return [row[-1] for row in m["confusion_last_column_abstain"]]

        assert skips(earlier) == skips(modern)
        assert sum(skips(earlier)) == 192
        gain = web["second_only"] - web["first_only"]
        assert gain == modern["correct"] - earlier["correct"]
        assert gain == 163
        assert (web["first_only"], web["second_only"]) == (405, 568)

    def test_training_selection(self):
        run = read("cnn")["training"]
        best = max(run["epochs"], key=lambda e: e["validation"])
        assert best["epoch"] == 13
        assert run["validation"] == best["validation"]
        assert len(run["epochs"]) == 15

    def test_runtime_evidence(self):
        for name in ["camera", "endurance", "physical", "synthetic"]:
            run = read(name)
            assert run["stopped"]
            assert run["released"]
            assert run["unexpected"] == 0
            np.testing.assert_allclose(run["frames"] / run["elapsed"], run["Hz"])
            assert run["median"] <= run["p95"]
        assert read("desktop")["stale_after_blank"]
        assert [len(scores) for scores in read("reference")["scores"]] == [7, 7]
