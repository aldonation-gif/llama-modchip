"""Regression test: no Hugging Face load in speculative/ may enable
trust_remote_code (that executes code shipped in the model repo).

AST-based so it runs without torch/transformers installed and without
downloading any model.
"""
import ast
import unittest
from pathlib import Path

SPECULATIVE_DIR = Path(__file__).resolve().parent


def _trust_remote_code_values(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "trust_remote_code":
                    values.append(kw.value)
    return values


class TrustRemoteCodeTest(unittest.TestCase):
    def test_no_trust_remote_code_true_anywhere(self):
        offenders = []
        for path in sorted(SPECULATIVE_DIR.rglob("*.py")):
            if path.name == Path(__file__).name:
                continue
            for value in _trust_remote_code_values(path):
                if not (isinstance(value, ast.Constant) and value.value is False):
                    offenders.append(f"{path.relative_to(SPECULATIVE_DIR)}:{value.lineno}")
        self.assertEqual(offenders, [])

    def test_engine_loads_tokenizer_and_model_with_false(self):
        values = _trust_remote_code_values(SPECULATIVE_DIR / "engine.py")
        self.assertEqual(len(values), 2)
        for value in values:
            self.assertIsInstance(value, ast.Constant)
            self.assertIs(value.value, False)


if __name__ == "__main__":
    unittest.main()
