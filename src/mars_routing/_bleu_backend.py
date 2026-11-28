"""Optional COCO BLEU-4 scorer. See docs/metrics.md#utility-scorers."""

from pycocoevalcap.bleu.bleu import Bleu


def compute_bleu(predictions: list[str], references: list[str]) -> float:
    gts = {i: [ref] for i, ref in enumerate(references)}
    res = {i: [pred] for i, pred in enumerate(predictions)}
    score, _ = Bleu(4).compute_score(gts, res)
    return score[3]
