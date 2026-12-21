# SPDX-License-Identifier: GPL-2.0-only
"""Offline unit tests for terminal/eval/ dataset and tool-call validation (no GPU required)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import dataset  # noqa: E402
import run_eval  # noqa: E402


class TestEvalDataset(unittest.TestCase):
    def test_nll_samples_cover_code_and_non_english(self) -> None:
        self.assertGreaterEqual(len(dataset.NLL_SAMPLES), 3)
        keys = " ".join(k for k in dataset.NLL_SAMPLES).lower()
        self.assertTrue("code" in keys or "python" in keys or "cpp" in keys, keys)
        self.assertTrue(any(tag in keys for tag in ("multi", "non", "fr", "zh", "es", "de", "jp")), keys)
        for name, text in dataset.NLL_SAMPLES.items():
            self.assertGreater(len(text), 80, f"Sample {name} too short")

    def test_greedy_prompts_count_and_uniqueness(self) -> None:
        self.assertEqual(len(dataset.GREEDY_30), 30)
        if isinstance(dataset.GREEDY_30, dict):
            self.assertEqual(len(set(dataset.GREEDY_30.values())), 30)
        else:
            self.assertEqual(len(set(dataset.GREEDY_30)), 30)

    def test_tool_schemas_20(self) -> None:
        self.assertEqual(len(dataset.TOOL_SCHEMAS_20), 20)
        names = [t["tool"]["function"]["name"] for t in dataset.TOOL_SCHEMAS_20]
        self.assertEqual(len(names), len(set(names)), "Duplicate tool schema names")
        for tc in dataset.TOOL_SCHEMAS_20:
            self.assertIn("user", tc)
            self.assertIn("parameters", tc["tool"]["function"])

    def test_niah_specs(self) -> None:
        self.assertGreaterEqual(len(dataset.NIAH_SPECS), 4)
        targets = [s["target_tokens"] for s in dataset.NIAH_SPECS]
        for expected in (4096, 8192, 16384, 32768):
            self.assertIn(expected, targets)

    def test_validate_tool_args(self) -> None:
        schema = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                    "required": ["city", "days"],
                },
            },
        }
        ok, err = run_eval.validate_tool_args({"city": "Tokyo", "days": 3}, schema)
        self.assertTrue(ok, err)
        ok_bad, _ = run_eval.validate_tool_args({"city": "Tokyo"}, schema)
        self.assertFalse(ok_bad)
        ok_type, _ = run_eval.validate_tool_args({"city": "Tokyo", "days": "three"}, schema)
        self.assertFalse(ok_type)


if __name__ == "__main__":
    unittest.main()
