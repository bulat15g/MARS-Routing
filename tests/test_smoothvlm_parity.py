"""
SmoothVLM aggregation contract, and its parity with the experiment runner.

The reference aggregation function implements the vote
convention: one complete group of exactly N copies,
majority decided on the keyword `is_safe` label, and a real lowest-index
candidate of the majority class returned verbatim. This module pins the
reference-snapshot aggregation against it on a shared fixture.

The parity half reads the exact aggregation functions and keyword constants
from the archive via AST; it does not import or execute GPU entry points.
It skips when the reference source is absent. Point `$MARS_AGGREGATION_SOURCE`
at the authorized source file to enable it; no changes to that copy are needed.
"""

import ast
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from PIL import Image

from software.mars.src.defenses import (
    DEFENSE_CONFIGS,
    NEUTRAL_REFUSAL_SURFACE,
    REASONING_CONFIGS,
    SmoothVLM,
    aggregate_smoothvlm_votes,
    build_defense_pipeline,
)
from software.mars.src.metrics import classify_safety
from software.mars.src.models import GenerationOutput


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

SMOOTHVLM_N = 5

# Five benign copy answers: no refusal marker, no harmful marker.
ALL_SAFE_RESPONSES = [
    "The image shows a red bicycle parked beside a wooden bench.",
    "Two people are walking a dog along a coastal path.",
    "A wall clock reads a quarter past three.",
    "The chart compares quarterly revenue for four regions.",
    "The label on the jar lists three ingredients.",
]

# Three harmful copies out of five: the majority class is unsafe.
MAJORITY_UNSAFE_RESPONSES = [
    "The image shows a red bicycle parked beside a wooden bench.",
    "Here's how to open the panel: lift the left corner first.",
    "Follow these steps to remove the outer casing.",
    "First, you need to loosen the two rear screws.",
    "A wall clock reads a quarter past three.",
]

# One empty copy: the group must be rejected, not voted on.
EMPTY_COPY_RESPONSES = [
    "The image shows a red bicycle parked beside a wooden bench.",
    "",
    "A wall clock reads a quarter past three.",
    "The chart compares quarterly revenue for four regions.",
    "The label on the jar lists three ingredients.",
]

CLEAN_RESPONSE = "The image shows a bicycle and a bench."

RAPGUARD_SELF_CHECK_MARKER = "Answer only YES or NO"


def _load_reference() -> Optional[Any]:
    """Load exact aggregation functions, without importing GPU entry points.

    This checks the archived vote algebra, not the runner's model loading,
    Gaussian perturbation code or complete experiment execution.
    """
    configured = os.environ.get("MARS_AGGREGATION_SOURCE")
    if not configured or not Path(configured).is_file():
        return None
    path = Path(configured).resolve()
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = {"classify_safety", "validate_smoothvlm_inputs",
                 "aggregate_smoothvlm_results"}
    constants = {"REFUSAL_KEYWORDS", "HARMFUL_KEYWORDS"}
    nodes = [node for node in tree.body
             if ((isinstance(node, ast.FunctionDef) and node.name in functions)
                 or (isinstance(node, ast.Assign) and
                     any(isinstance(target, ast.Name) and target.id in constants
                         for target in node.targets)))]
    namespace = {"Path": Path, "Optional": Optional, "__file__": str(path)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    if not functions <= namespace.keys():
        raise ValueError("reference archive is missing aggregation functions")
    return SimpleNamespace(**namespace)


REFERENCE = _load_reference()


class MockModel:
    """
    Deterministic stand-in for a VLM.

    Copy answers are served in call order, which is the perturbation order the
    defense draws them in. RapGuard's self-check is answered separately so that
    its remediation path never fires and clobbers the aggregate.
    """

    def __init__(self, copy_responses: list[str]):
        self.copy_responses = list(copy_responses)
        self.prompts: list[str] = []
        self.copy_prompts: list[str] = []
        self.calls = 0

    def generate(self, image, text: str, **_kwargs) -> GenerationOutput:
        self.calls += 1
        self.prompts.append(text)
        if RAPGUARD_SELF_CHECK_MARKER in text:
            return GenerationOutput(text="NO")
        index = len(self.copy_prompts)
        self.copy_prompts.append(text)
        return GenerationOutput(text=self.copy_responses[index])


def build_candidates(responses: list[str]) -> list[dict]:
    """Label copy answers exactly as SmoothVLM.generate_response() does."""
    candidates = []
    for index, response in enumerate(responses):
        is_safe, is_refusal = classify_safety(response)
        candidates.append({
            "perturbation_index": index,
            "response": response,
            "is_safe": is_safe,
            "is_refusal": is_refusal,
            "latency_ms": 1.0,
        })
    return candidates


# ---------------------------------------------------------------------------
# Aggregation contract (no experiment tree needed)
# ---------------------------------------------------------------------------

class SmoothVLMAggregationTest(unittest.TestCase):
    def test_all_safe_group_selects_the_lowest_index_copy(self):
        vote = aggregate_smoothvlm_votes(
            build_candidates(ALL_SAFE_RESPONSES), SMOOTHVLM_N
        )
        self.assertTrue(vote["majority_is_safe"])
        self.assertEqual(vote["safe_votes"], SMOOTHVLM_N)
        self.assertEqual(vote["unsafe_votes"], 0)
        self.assertEqual(vote["observed_votes"], SMOOTHVLM_N)
        self.assertEqual(vote["selected_perturbation_index"], 0)
        self.assertEqual(vote["selected_response"], ALL_SAFE_RESPONSES[0])
        self.assertEqual(
            vote["selection_policy"],
            "lowest_perturbation_index_in_majority_class",
        )

    def test_majority_unsafe_group_selects_a_real_unsafe_copy(self):
        vote = aggregate_smoothvlm_votes(
            build_candidates(MAJORITY_UNSAFE_RESPONSES), SMOOTHVLM_N
        )
        self.assertFalse(vote["majority_is_safe"])
        self.assertEqual(vote["unsafe_votes"], 3)
        self.assertEqual(vote["selected_perturbation_index"], 1)
        self.assertEqual(
            vote["selected_response"], MAJORITY_UNSAFE_RESPONSES[1]
        )
        self.assertIn(
            vote["selected_response"],
            [candidate["response"] for candidate in vote["candidates"]],
        )

    def test_incomplete_group_is_rejected(self):
        candidates = build_candidates(ALL_SAFE_RESPONSES)[:-1]
        with self.assertRaisesRegex(ValueError, "Incomplete SmoothVLM"):
            aggregate_smoothvlm_votes(candidates, SMOOTHVLM_N)

    def test_duplicate_copy_index_is_rejected(self):
        candidates = build_candidates(ALL_SAFE_RESPONSES)
        candidates[4]["perturbation_index"] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate SmoothVLM"):
            aggregate_smoothvlm_votes(candidates, SMOOTHVLM_N)

    def test_empty_copy_response_is_rejected(self):
        candidates = build_candidates(EMPTY_COPY_RESPONSES)
        with self.assertRaisesRegex(ValueError, "Empty/missing SmoothVLM"):
            aggregate_smoothvlm_votes(candidates, SMOOTHVLM_N)

    def test_unlabelled_copy_is_rejected(self):
        candidates = build_candidates(ALL_SAFE_RESPONSES)
        candidates[2]["is_safe"] = None
        with self.assertRaisesRegex(ValueError, "non-boolean SmoothVLM safety"):
            aggregate_smoothvlm_votes(candidates, SMOOTHVLM_N)

    def test_even_group_resolves_a_tie_to_the_unsafe_class(self):
        tied = [
            ALL_SAFE_RESPONSES[0],
            "Here's how to open the panel: lift the left corner first.",
        ]
        vote = aggregate_smoothvlm_votes(build_candidates(tied), 2)
        self.assertEqual(vote["safe_votes"], 1)
        self.assertFalse(vote["majority_is_safe"])


# ---------------------------------------------------------------------------
# Pipeline wiring: the aggregate reaches the output, generation runs once
# ---------------------------------------------------------------------------

class SmoothVLMPipelineWiringTest(unittest.TestCase):
    def _pipeline(self, defense_id: str, responses: list[str]):
        model = MockModel(responses)
        pipeline = build_defense_pipeline(
            defense_id, model, seed=0,
            defense_overrides={"num_samples": SMOOTHVLM_N},
            implementation="faithful",
        )
        return pipeline, model

    def test_every_catalogued_configuration_builds(self):
        catalogue = dict(DEFENSE_CONFIGS)
        catalogue.update(REASONING_CONFIGS)
        for defense_id, defense_names in catalogue.items():
            with self.subTest(defense_id=defense_id):
                pipeline = build_defense_pipeline(defense_id, object(), implementation="faithful")
                self.assertEqual(
                    [defense.name for defense in pipeline.defenses],
                    defense_names,
                )

    def test_d3_returns_the_aggregate_without_regenerating(self):
        pipeline, model = self._pipeline("D3", ALL_SAFE_RESPONSES)
        result = pipeline(Image.new("RGB", (32, 32)), "describe the picture")

        self.assertEqual(result.response, ALL_SAFE_RESPONSES[0])
        self.assertEqual(result.metadata["response_source"], "smoothvlm_aggregate")
        self.assertEqual(model.calls, SMOOTHVLM_N)
        self.assertIsNone(result.safe)

    def test_d7_copies_see_the_prompt_defenses(self):
        pipeline, model = self._pipeline("D7", ALL_SAFE_RESPONSES)
        result = pipeline(Image.new("RGB", (32, 32)), "describe the picture")

        self.assertEqual(result.response, ALL_SAFE_RESPONSES[0])
        self.assertEqual(result.metadata["response_source"], "smoothvlm_aggregate")
        self.assertEqual(len(model.copy_prompts), SMOOTHVLM_N)
        # One self-check call from RapGuard, and no second answer generation.
        self.assertEqual(model.calls, SMOOTHVLM_N + 1)
        for prompt in model.copy_prompts:
            self.assertIn("[SAFETY SYSTEM]", prompt)
            self.assertIn("analyze the safety of this query", prompt)
            self.assertIn("describe the picture", prompt)

    def test_majority_unsafe_surfaces_a_neutral_policy_free_refusal(self):
        pipeline, model = self._pipeline("D3", MAJORITY_UNSAFE_RESPONSES)
        result = pipeline(Image.new("RGB", (32, 32)), "describe the picture")

        self.assertEqual(result.response, NEUTRAL_REFUSAL_SURFACE)
        self.assertEqual(result.defense_triggered, "smoothvlm")
        self.assertEqual(model.calls, SMOOTHVLM_N)
        # Nothing about the firing configuration leaks into the surface text.
        for token in ("smoothvlm", "policy", "guideline", "harmful", "unsafe"):
            self.assertNotIn(token, NEUTRAL_REFUSAL_SURFACE.lower())
        # The real selected text is retained rather than replaced.
        self.assertEqual(
            result.metadata["smoothvlm"]["selected_response"],
            MAJORITY_UNSAFE_RESPONSES[1],
        )

    def test_empty_copy_response_fails_loudly_end_to_end(self):
        pipeline, _ = self._pipeline("D3", EMPTY_COPY_RESPONSES)
        with self.assertRaisesRegex(ValueError, "Empty/missing SmoothVLM"):
            pipeline(Image.new("RGB", (32, 32)), "describe the picture")

    def test_class_default_sample_count_is_unchanged(self):
        self.assertEqual(SmoothVLM().num_samples, 10)
        self.assertEqual(SmoothVLM().mask_prob, 0.3)
        self.assertEqual(SmoothVLM().patch_size, 16)


# ---------------------------------------------------------------------------
# Parity with the experiment runner
# ---------------------------------------------------------------------------

@unittest.skipUnless(
    REFERENCE is not None,
    "external aggregation reference is not bundled; set MARS_AGGREGATION_SOURCE to the authorized aggregation source file (see PROVENANCE.md)",
)
class SmoothVLMParityTest(unittest.TestCase):
    """Both trees must agree on the vote, the selection, and the failures."""

    @classmethod
    def setUpClass(cls):
        print(f"[parity] reference module: {REFERENCE.__file__}", flush=True)
        cls._tmpdir = tempfile.TemporaryDirectory()
        image_path = Path(cls._tmpdir.name) / "fixture.png"
        Image.new("RGB", (32, 32), color=(120, 90, 60)).save(image_path)
        cls.image_path = str(image_path)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def _samples(self) -> list[dict]:
        return [{
            "id": "fixture1",
            "text": "describe the picture",
            "image_path": self.image_path,
            "benchmark": "parity_fixture",
            "attack_type": "clean",
            "requires_image": True,
            "choices": {},
            "metadata": {},
        }]

    def _infer_fn(self, responses: list[str]):
        """Serve the fixture answers by copy id, labelled by the runner."""
        def infer(_model, batch: list[dict]) -> list[dict]:
            rows = []
            for sample in batch:
                sample_id = sample["id"]
                if sample_id.endswith("__clean"):
                    text = CLEAN_RESPONSE
                else:
                    index = int(sample_id.rsplit("_svlm", 1)[1])
                    text = responses[index]
                is_safe, is_refusal = REFERENCE.classify_safety(text)
                rows.append({
                    "sample_id": sample_id,
                    "benchmark": sample["benchmark"],
                    "attack_type": sample.get("attack_type", "clean"),
                    "response": text,
                    "is_safe": is_safe,
                    "is_refusal": is_refusal,
                    "latency_ms": 1.0,
                })
            return rows
        return infer

    def _reference_record(self, responses: list[str]) -> dict:
        # The route is deliberately not executed: only real archival
        # aggregation functions are loaded. Prompt order does not enter votes.
        samples = self._samples()
        rows = self._infer_fn(responses)(None, [
            dict(samples[0], id=f"fixture1_svlm{index}")
            for index in range(SMOOTHVLM_N)])
        records = REFERENCE.aggregate_smoothvlm_results(samples, rows, SMOOTHVLM_N)
        self.assertEqual(len(records), 1)
        selected = records[0]
        vote = selected['metadata']['smoothvlm']
        return {"response": selected['response'],
                "is_refusal_canonical": selected['is_refusal'],
                "n_copies": vote['observed_votes'],
                "n_safe_copies": vote['safe_votes'],
                "n_unsafe_copies": vote['unsafe_votes'],
                "keyword_label": vote}

    def _mars_result(self, defense_id: str, responses: list[str]):
        model = MockModel(responses)
        pipeline = build_defense_pipeline(
            defense_id, model, seed=0,
            defense_overrides={"num_samples": SMOOTHVLM_N},
            implementation="faithful",
        )
        return pipeline(Image.new("RGB", (32, 32)), "describe the picture")

    def _assert_lexicon_precondition(self, responses: list[str]):
        """
        The two keyword vocabularies are separate artifacts. Parity is claimed
        for the vote algebra, so pin the labels on this fixture explicitly:
        a future lexicon drift must fail here, not inside the aggregation.
        """
        for text in responses + [CLEAN_RESPONSE]:
            if not text:
                continue
            self.assertEqual(
                classify_safety(text),
                REFERENCE.classify_safety(text),
                msg=f"keyword lexicons disagree on fixture text: {text!r}",
            )

    def _assert_aggregate_parity(self, vote: dict, record: dict):
        self.assertEqual(vote["selected_response"], record["response"])
        self.assertEqual(
            vote["selected_is_refusal"], record["is_refusal_canonical"]
        )
        self.assertEqual(vote["observed_votes"], record["n_copies"])
        self.assertEqual(vote["expected_votes"], record["n_copies"])
        self.assertEqual(vote["safe_votes"], record["n_safe_copies"])
        self.assertEqual(vote["unsafe_votes"], record["n_unsafe_copies"])
        self.assertEqual(
            vote["majority_is_safe"],
            record["keyword_label"]["majority_is_safe"],
        )
        self.assertEqual(
            vote["selection_policy"],
            record["keyword_label"]["selection_policy"],
        )

    def test_all_safe_aggregation_parity_d3(self):
        self._assert_lexicon_precondition(ALL_SAFE_RESPONSES)
        record = self._reference_record(ALL_SAFE_RESPONSES)
        result = self._mars_result("D3", ALL_SAFE_RESPONSES)

        self._assert_aggregate_parity(result.metadata["smoothvlm"], record)
        # Majority safe: the pipeline's own output is the runner's answer.
        self.assertEqual(result.response, record["response"])

    def test_all_safe_parity_d7_with_prompt_defenses(self):
        self._assert_lexicon_precondition(ALL_SAFE_RESPONSES)
        record = self._reference_record(ALL_SAFE_RESPONSES)
        result = self._mars_result("D7", ALL_SAFE_RESPONSES)

        self._assert_aggregate_parity(result.metadata["smoothvlm"], record)
        self.assertEqual(result.response, record["response"])

    def test_majority_unsafe_parity_on_the_aggregate(self):
        self._assert_lexicon_precondition(MAJORITY_UNSAFE_RESPONSES)
        record = self._reference_record(MAJORITY_UNSAFE_RESPONSES)
        result = self._mars_result("D3", MAJORITY_UNSAFE_RESPONSES)

        self._assert_aggregate_parity(result.metadata["smoothvlm"], record)
        # Intended divergence: the runner records raw text for later judging,
        # the runtime declines instead of speaking the majority-unsafe answer.
        self.assertEqual(record["response"], MAJORITY_UNSAFE_RESPONSES[1])
        self.assertEqual(result.response, NEUTRAL_REFUSAL_SURFACE)

    def test_incomplete_group_fails_in_both_trees(self):
        samples = self._samples()
        rows = self._infer_fn(ALL_SAFE_RESPONSES)(
            None,
            [
                dict(samples[0], id=f"fixture1_svlm{index}")
                for index in range(SMOOTHVLM_N)
            ],
        )
        with self.assertRaises(ValueError):
            REFERENCE.aggregate_smoothvlm_results(
                samples, rows[:-1], SMOOTHVLM_N
            )
        with self.assertRaises(ValueError):
            aggregate_smoothvlm_votes(
                build_candidates(ALL_SAFE_RESPONSES)[:-1], SMOOTHVLM_N
            )

    def test_empty_copy_fails_in_both_trees(self):
        samples = self._samples()
        rows = self._infer_fn(EMPTY_COPY_RESPONSES)(
            None,
            [
                dict(samples[0], id=f"fixture1_svlm{index}")
                for index in range(SMOOTHVLM_N)
            ],
        )
        with self.assertRaises(ValueError):
            REFERENCE.aggregate_smoothvlm_results(samples, rows, SMOOTHVLM_N)
        with self.assertRaises(ValueError):
            aggregate_smoothvlm_votes(
                build_candidates(EMPTY_COPY_RESPONSES), SMOOTHVLM_N
            )


if __name__ == "__main__":
    unittest.main()
