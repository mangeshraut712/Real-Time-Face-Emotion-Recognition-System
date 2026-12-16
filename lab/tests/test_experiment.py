import math
import unittest

import cv2 as cv

from scripts.compare import Experiment, inputs, metrics


class ExperimentTests(unittest.TestCase):
    def test_coverage_and_abstentions(self):
        results = metrics([0, 0, 1, 2], [0, 1, 1, None])
        assert results["coverage"] == 0.75
        assert results["accuracy_including_abstentions"] == 0.5
        assert results["confusion_last_column_abstain"][2][7] == 1
        assert math.isclose(results["macro_f1_seven_classes"], (2 / 3 + 2 / 3) / 7)

    def test_both_pipelines(self):
        exp = Experiment()
        for case, image, _ in inputs(None):
            if case not in {"portrait", "blank", "pair"}:
                continue
            height, width = image.shape[:2]
            frame = cv.resize(image, (640, int(640 * height / width)), interpolation=cv.INTER_AREA)
            for pipeline in (exp.archived, exp.current):
                with self.subTest(case=case, pipeline=pipeline.__name__):
                    count, scores = pipeline(frame)
                    assert count == {"portrait": 1, "blank": 0, "pair": 2}[case]
                    if case == "blank" or (case == "pair" and pipeline == exp.current):
                        assert scores is None
                    else:
                        assert math.isclose(float(scores.sum()), 1.0, abs_tol=1e-5)
                        if case == "portrait":
                            assert scores.argmax() == 3
