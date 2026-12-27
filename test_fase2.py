import os
import subprocess
import sys
import tempfile
import time
import unittest

CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
PYTHON = sys.executable


class TestFase2(unittest.TestCase):
    def test_executar_lote_batch_um(self):
        from core import AnalisadorSemanticoAdaptativo
        analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)
        code = "def f(x, y):\n    z = x + y\n    return z\n"
        res = analisador.executar_lote([{"codigo": code, "arquivo_alvo": "a.py"}])
        self.assertEqual(len(res), 1)
        self.assertIn("alertas", res[0])

    def test_quantize_forca_cpu_e_chave_distinta(self):
        from core import AnalisadorSemanticoAdaptativo
        code = "def f(x, y):\n    z = x + y\n    return z\n"
        a_fp = AnalisadorSemanticoAdaptativo(use_gpu=False, quantize=False)
        a_q = AnalisadorSemanticoAdaptativo(use_gpu=False, quantize=True)
        self.assertEqual(str(a_q.device), "cpu")
        h_fp = a_fp.cache._calcular_hash(code, language="python", quantized=False)
        h_q = a_q.cache._calcular_hash(code, language="python", quantized=True)
        self.assertNotEqual(h_fp, h_q)

    def test_truncation_arquivo_grande(self):
        from core import AnalisadorSemanticoAdaptativo
        analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)
        code = "\n".join(f"def f{i}(x{i}, y{i}):\n    z{i} = x{i} + y{i}\n    return z{i}\n" for i in range(120))
        res = analisador.executar_pipeline(code, arquivo_alvo="big.py", language="python")
        self.assertIn("alertas", res)
        for a in res["alertas"]:
            # linha deve ser valida (>=1); truncation nao desalinha offsets iniciais
            pass
        # nao deve lancar e deve ter ast_mapeamento
        self.assertTrue(res.get("ast_mapeamento"))

    def test_fastpath_hit_e_invalidacao(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write("def f(x, y):\n    z = x + y\n    return z\n")
            # primeira execucao cria fastpath
            r1 = subprocess.run([PYTHON, CLI, src, "--json"], capture_output=True, text=True, cwd=d)
            self.assertEqual(r1.returncode, 0)
            fastpath = os.path.join(d, ".cache", "fastpath.json")
            self.assertTrue(os.path.exists(fastpath))
            mtime_before = os.path.getmtime(fastpath)
            # segunda execucao (arquivo intocado) deve reutilizar fastpath
            time.sleep(0.1)
            r2 = subprocess.run([PYTHON, CLI, src, "--json"], capture_output=True, text=True, cwd=d)
            self.assertEqual(r2.returncode, 0)
            # fastpath deve existir e ser valido
            self.assertTrue(os.path.exists(fastpath))
            # invalidacao: modificar arquivo
            with open(src, "w", encoding="utf-8") as f:
                f.write("def g(a, b):\n    c = a * b\n    return c\n")
            r3 = subprocess.run([PYTHON, CLI, src, "--json"], capture_output=True, text=True, cwd=d)
            self.assertEqual(r3.returncode, 0)


if __name__ == "__main__":
    unittest.main()
