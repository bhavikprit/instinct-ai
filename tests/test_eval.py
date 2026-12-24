"""
Unit tests for DecisionBench automated evaluation and leaderboard generator.
"""

import ast
import os
import pathlib
import tempfile
import unittest
from reflex.eval import evaluate_backend, generate_leaderboard
from reflex.client import Reflex
from reflex.bench_cases import BENCHMARK_CASES


class TestDecisionBenchEval(unittest.TestCase):

    def test_evaluate_local_backend(self):
        rx = Reflex(backend="local")
        metrics = evaluate_backend(rx)
        self.assertIn("accuracy", metrics)
        self.assertIn("brier_score", metrics)
        self.assertIn("ece", metrics)
        self.assertIn("p50_latency_ms", metrics)
        self.assertGreater(metrics["accuracy"], 0.0)
        self.assertLess(metrics["brier_score"], 1.0)

    def test_generate_leaderboard_markdown(self):
        report = generate_leaderboard()
        self.assertIn("# 🏆 DecisionBench Official Leaderboard", report)
        self.assertIn("Reflex Local", report)
        self.assertIn("Reflex PureSemantic", report)
        # Only engines that were actually run may appear in the report.
        self.assertNotIn("Claude", report)
        self.assertNotIn("GPT", report)
        self.assertIn(f"{len(BENCHMARK_CASES)} test cases", report)
        self.assertIn("|", report)

    def test_generate_leaderboard_file_export(self):
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            generate_leaderboard(output_path=tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            with open(tmp_path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("Official Leaderboard", content)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_package_does_not_import_unshipped_folders(self):
        """These folders are excluded from the wheel, so importing them crashes pip installs."""
        unshipped = {"benchmarks", "examples", "tests", "packages", "reflex_c"}
        root = pathlib.Path(__file__).resolve().parent.parent
        offenders = []
        for package in ("reflex", "instinct"):
            for path in (root / package).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module or ""]
                    else:
                        continue
                    if any(name.split(".")[0] in unshipped for name in names):
                        offenders.append(f"{path.relative_to(root)}:{node.lineno}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
