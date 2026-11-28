"""Optional COCO CIDEr-D scorer."""

from pycocoevalcap.cider.cider import Cider


def compute_cider(predictions: list[str], references: list[str]) -> float:
    gts = {i: [ref] for i, ref in enumerate(references)}
    res = {i: [pred] for i, pred in enumerate(predictions)}
    score, _ = Cider().compute_score(gts, res)
    return score
