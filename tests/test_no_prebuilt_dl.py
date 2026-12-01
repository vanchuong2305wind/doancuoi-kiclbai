import ast
import os
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

FORBIDDEN_TOP_LEVEL_MODULES = {
    "transformers",
    "tiktoken",
    "tokenizers",
    "sentencepiece",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
}

FORBIDDEN_NN_ATTRS = {
    "Transformer",
    "TransformerDecoder",
    "TransformerDecoderLayer",
    "MultiheadAttention",
    "Linear",
    "Embedding",
    "LayerNorm",
    "RMSNorm",
    "CrossEntropyLoss",
    "GELU",
    "SiLU",
}

FORBIDDEN_F_ATTRS = {
    "scaled_dot_product_attention",
    "linear",
    "embedding",
    "layer_norm",
    "rms_norm",
    "cross_entropy",
    "softmax",
    "log_softmax",
    "logsigmoid",
    "silu",
}

FORBIDDEN_TORCH_QUANT_PATHS = {
    "torch.quantization",
    "torch.ao.quantization",
}


def _resolve_attr_chain(node: ast.AST) -> str | None:
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


class PurePyTorchASTVisitor(ast.NodeVisitor):
    def __init__(self, filepath: Path):
        self.filepath = filepath
        self.violations: list[str] = []
        self.nn_aliases: set[str] = set()
        self.f_aliases: set[str] = set()
        self.torch_aliases: set[str] = set()

    def _add_violation(self, lineno: int, msg: str) -> None:
        self.violations.append(f"{self.filepath}:{lineno}: {msg}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.name
            top = name.split(".")[0]
            if top in FORBIDDEN_TOP_LEVEL_MODULES:
                self._add_violation(node.lineno, f"Forbidden import '{name}'")
            for qpath in FORBIDDEN_TORCH_QUANT_PATHS:
                if name == qpath or name.startswith(qpath + "."):
                    self._add_violation(node.lineno, f"Forbidden quantization import '{name}'")
            if name == "torch":
                self.torch_aliases.add(alias.asname or "torch")
            elif name == "torch.nn":
                self.nn_aliases.add(alias.asname or "torch.nn")
            elif name == "torch.nn.functional":
                self.f_aliases.add(alias.asname or "torch.nn.functional")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        top = module.split(".")[0] if module else ""
        if top in FORBIDDEN_TOP_LEVEL_MODULES:
            self._add_violation(node.lineno, f"Forbidden import from '{module}'")
        for qpath in FORBIDDEN_TORCH_QUANT_PATHS:
            if module == qpath or module.startswith(qpath + "."):
                self._add_violation(node.lineno, f"Forbidden quantization import from '{module}'")

        if module == "torch":
            for alias in node.names:
                if alias.name == "nn":
                    self.nn_aliases.add(alias.asname or "nn")
                elif alias.name == "quantization":
                    self._add_violation(node.lineno, "Forbidden 'from torch import quantization'")
        elif module == "torch.ao":
            for alias in node.names:
                if alias.name == "quantization":
                    self._add_violation(node.lineno, "Forbidden 'from torch.ao import quantization'")
        elif module == "torch.nn":
            for alias in node.names:
                if alias.name == "functional":
                    self.f_aliases.add(alias.asname or "functional")
                elif alias.name in FORBIDDEN_NN_ATTRS:
                    self._add_violation(node.lineno, f"Forbidden import 'torch.nn.{alias.name}'")
        elif module == "torch.nn.functional":
            for alias in node.names:
                if alias.name in FORBIDDEN_F_ATTRS:
                    self._add_violation(node.lineno, f"Forbidden import 'torch.nn.functional.{alias.name}'")

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        chain = _resolve_attr_chain(node)
        if chain:
            for qpath in FORBIDDEN_TORCH_QUANT_PATHS:
                if chain == qpath or chain.startswith(qpath + "."):
                    self._add_violation(node.lineno, f"Forbidden quantization usage '{chain}'")

            parts = chain.split(".")
            # Check nn.<Attr> or torch.nn.<Attr>
            if len(parts) >= 2:
                prefix = ".".join(parts[:-1])
                attr = parts[-1]
                if (
                    prefix in self.nn_aliases
                    or prefix == "nn"
                    or prefix.endswith(".nn")
                ) and attr in FORBIDDEN_NN_ATTRS:
                    self._add_violation(node.lineno, f"Forbidden prebuilt nn usage '{chain}'")
                if (
                    prefix in self.f_aliases
                    or prefix == "F"
                    or prefix == "functional"
                    or prefix.endswith(".nn.functional")
                ) and attr in FORBIDDEN_F_ATTRS:
                    self._add_violation(node.lineno, f"Forbidden prebuilt F usage '{chain}'")
                if (prefix in self.torch_aliases or prefix == "torch") and attr in {
                    "softmax",
                    "log_softmax",
                }:
                    self._add_violation(node.lineno, f"Forbidden torch.{attr} usage '{chain}'")
        self.generic_visit(node)


class TestNoPrebuiltDL(unittest.TestCase):
    def test_src_exists_and_has_py_files(self) -> None:
        self.assertTrue(SRC_DIR.exists(), f"Missing src directory at {SRC_DIR}")
        py_files = sorted(SRC_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "No .py files found under src/")

    def test_pure_pytorch_ast_compliance(self) -> None:
        py_files = sorted(SRC_DIR.rglob("*.py"))
        self.assertGreater(len(py_files), 0, "No .py files found under src/")
        all_violations: list[str] = []
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            visitor = PurePyTorchASTVisitor(path.relative_to(PROJECT_ROOT))
            visitor.visit(tree)
            all_violations.extend(visitor.violations)

        if all_violations:
            formatted = "\n".join(all_violations)
            self.fail(f"Found forbidden prebuilt DL imports/usages in src/:\n{formatted}")


if __name__ == "__main__":
    unittest.main()
