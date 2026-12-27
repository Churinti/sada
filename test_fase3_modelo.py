import os
import subprocess
import sys
import tempfile
import unittest

CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
PYTHON = sys.executable


class TestFase3Modelo(unittest.TestCase):
    def test_chave_cache_distinta_por_modelo(self):
        from core import SemanticCache
        with tempfile.TemporaryDirectory() as d:
            c = SemanticCache(cache_dir=d)
            code = "def f(x): return x\n"
            h1 = c._calcular_hash(code, language="python", model_id="microsoft/codebert-base")
            h2 = c._calcular_hash(code, language="python", model_id="microsoft/graphcodebert-base")
            self.assertNotEqual(h1, h2)

    def test_analyzer_guarda_model_name(self):
        from core import AnalisadorSemanticoAdaptativo
        a = AnalisadorSemanticoAdaptativo(use_gpu=False, model_name="microsoft/codebert-base")
        self.assertEqual(a.model_name, "microsoft/codebert-base")

    def test_cli_model_e_modelo_no_json(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write("def f(x, y):\n    z = x + y\n    return z\n")
            r = subprocess.run(
                [PYTHON, CLI, src, "--model", "microsoft/codebert-base", "--json"],
                capture_output=True, text=True, cwd=os.path.dirname(CLI),
            )
            self.assertEqual(r.returncode, 0)
            # extrai json do stdout (ignora warnings)
            import json
            start = r.stdout.find("[\n")
            data = json.loads(r.stdout[start:])
            self.assertEqual(data[0].get("modelo"), "microsoft/codebert-base")


if __name__ == "__main__":
    unittest.main()
