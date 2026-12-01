import sys
import types
from types import SimpleNamespace
import numpy as np

try:
    import pyquaternion  # noqa: F401
except ImportError:
    sys.modules.setdefault("pyquaternion", types.SimpleNamespace(Quaternion=object))

from cityscapesscripts.evaluation.evalInstanceLevelSemanticLabeling import (
    evaluateMatches,
)


def _make_args(inst_labels, overlaps=None):
    return SimpleNamespace(
        overlaps=np.array([0.5]) if overlaps is None else overlaps,
        minRegionSizes=np.array([100]),
        distanceThs=np.array([float("inf")]),
        distanceConfs=np.array([-float("inf")]),
        distanceAvailable=False,
        instLabels=inst_labels,
    )


def test_evaluate_matches_all_predictions_ignored_returns_zero_ap():
    args = _make_args(["bicycle"], overlaps=np.arange(0.5, 1.0, 0.05))
    matches = {
        "img1": {
            "groundTruth": {
                "bicycle": [
                    {
                        "instID": 33000,
                        "pixelCount": 200,
                        "medDist": float("inf"),
                        "distConf": 0.0,
                        "matchedPred": [],
                    }
                ]
            },
            "prediction": {
                "bicycle": [
                    {
                        "pixelCount": 200,
                        "confidence": 0.9,
                        "voidIntersection": 195,
                        "matchedGt": [],
                    }
                ]
            },
        }
    }

    ap = evaluateMatches(matches, args)
    assert ap.shape == (1, 1, len(args.overlaps))
    assert np.all(ap == 0.0)


def test_evaluate_matches_matched_unmatched_and_no_gt():
    args = _make_args(["person", "car", "rider"], overlaps=np.array([0.5]))
    matches = {
        "img1": {
            "groundTruth": {
                "person": [
                    {
                        "instID": 24000,
                        "pixelCount": 200,
                        "medDist": float("inf"),
                        "distConf": 0.0,
                        "matchedPred": [
                            {
                                "intersection": 180,
                                "pixelCount": 200,
                                "confidence": 0.95,
                            }
                        ],
                    }
                ],
                "car": [
                    {
                        "instID": 26000,
                        "pixelCount": 200,
                        "medDist": float("inf"),
                        "distConf": 0.0,
                        "matchedPred": [],
                    }
                ],
                "rider": [],
            },
            "prediction": {
                "person": [
                    {
                        "pixelCount": 200,
                        "confidence": 0.95,
                        "voidIntersection": 0,
                        "matchedGt": [
                            {
                                "instID": 24000,
                                "intersection": 180,
                                "pixelCount": 200,
                                "medDist": float("inf"),
                                "distConf": 0.0,
                            }
                        ],
                    }
                ],
                "car": [
                    {
                        "pixelCount": 200,
                        "confidence": 0.8,
                        "voidIntersection": 0,
                        "matchedGt": [],
                    }
                ],
                "rider": [
                    {
                        "pixelCount": 200,
                        "confidence": 0.7,
                        "voidIntersection": 0,
                        "matchedGt": [],
                    }
                ],
            },
        }
    }

    ap = evaluateMatches(matches, args)
    assert np.isclose(ap[0, 0, 0], 1.0)
    assert ap[0, 1, 0] == 0.0
    assert np.isnan(ap[0, 2, 0])
