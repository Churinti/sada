import os
import tempfile
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.join(ROOT, ".cache", "onnx")
CORPUS = os.path.join(ROOT, "benchmarks", "corpus", "py_small.py")


def _chaves_alertas(res):
    return {(a["camada"], a["origem"], a["destino"]) for a in res["alertas"]}


class TestFase4Onnx(unittest.TestCase):
    def test_chave_cache_isola_backend(self):
        from core import SemanticCache
        with tempfile.TemporaryDirectory() as d:
            c = SemanticCache(cache_dir=d)
            code = "def f(x): return x\n"
            h_pt = c._calcular_hash(code, language="python", model_id="microsoft/codebert-base", backend="pytorch")
            h_on = c._calcular_hash(code, language="python", model_id="microsoft/codebert-base", backend="onnx")
            h_q = c._calcular_hash(code, language="python", quantized=True, model_id="microsoft/codebert-base", backend="onnx")
            self.assertNotEqual(h_pt, h_on)
            self.assertNotEqual(h_on, h_q)

    def test_onnx_fp32_paridade_com_torch(self):
        from core import AnalisadorSemanticoAdaptativo
        with open(CORPUS, encoding="utf-8") as f:
            code = f.read()
        with tempfile.TemporaryDirectory() as d:
            a_pt = AnalisadorSemanticoAdaptativo(cache_dir=d, use_gpu=False, backend="pytorch")
            res_pt = a_pt.executar_pipeline(code, arquivo_alvo="py_small.py", language="python")
            a_on = AnalisadorSemanticoAdaptativo(cache_dir=d, use_gpu=False, backend="onnx", onnx_dir=ONNX_DIR)
            res_on = a_on.executar_pipeline(code, arquivo_alvo="py_small.py", language="python")
        self.assertEqual(a_on.backend, "onnx")
        self.assertIsNone(a_on.model)
        self.assertEqual(_chaves_alertas(res_pt), _chaves_alertas(res_on))
        self.assertGreater(len(res_on["alertas"]), 0)
        scores_pt = {
            (a["camada"], a["origem"], a["destino"]): a["peso_atencao"]
            for a in res_pt["alertas"]
        }
        max_diff = max(
            abs(scores_pt[(a["camada"], a["origem"], a["destino"])] - a["peso_atencao"])
            for a in res_on["alertas"]
        )
        self.assertLess(max_diff, 1e-4)

    def test_onnx_lote_micro_batch_ordem(self):
        from core import AnalisadorSemanticoAdaptativo
        itens = [
            {"codigo": f"def f{i}(x):\n    y = x + {i}\n    return y\n", "arquivo_alvo": f"arq_{i}.py"}
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as d:
            a = AnalisadorSemanticoAdaptativo(cache_dir=d, use_gpu=False, backend="onnx", onnx_dir=ONNX_DIR)
            antigo = os.environ.get("SADA_ONNX_BATCH_SIZE")
            try:
                os.environ["SADA_ONNX_BATCH_SIZE"] = "4"
                res_micro = a.executar_lote(itens, language="python")
                os.environ["SADA_ONNX_BATCH_SIZE"] = "0"
                res_sem = a.executar_lote(itens, language="python")
            finally:
                if antigo is None:
                    os.environ.pop("SADA_ONNX_BATCH_SIZE", None)
                else:
                    os.environ["SADA_ONNX_BATCH_SIZE"] = antigo
        self.assertEqual([r["arquivo_alvo"] for r in res_micro], [f"arq_{i}.py" for i in range(6)])
        self.assertEqual([r["arquivo_alvo"] for r in res_sem], [f"arq_{i}.py" for i in range(6)])
        self.assertEqual(
            [_chaves_alertas(r) for r in res_micro],
            [_chaves_alertas(r) for r in res_sem],
        )

    def test_onnx_quantize_usa_qint8(self):
        from core import AnalisadorSemanticoAdaptativo
        with open(CORPUS, encoding="utf-8") as f:
            code = f.read()
        with tempfile.TemporaryDirectory() as d:
            a_fp = AnalisadorSemanticoAdaptativo(cache_dir=d, use_gpu=False, backend="onnx", onnx_dir=ONNX_DIR)
            a_q = AnalisadorSemanticoAdaptativo(
                cache_dir=d, use_gpu=False, backend="onnx", quantize=True, onnx_dir=ONNX_DIR
            )
            self.assertEqual(str(a_q.device), "cpu")
            self.assertTrue(a_q._caminho_onnx(quantized=True).endswith("model_qint8.onnx"))
            self.assertNotEqual(
                a_fp.cache._calcular_hash(code, language="python", quantized=False, model_id=a_q.model_name, backend="onnx"),
                a_q.cache._calcular_hash(code, language="python", quantized=True, model_id=a_q.model_name, backend="onnx"),
            )
            res = a_q.executar_pipeline(code, arquivo_alvo="py_small.py", language="python")
        self.assertEqual(res["versao_schema"], "1.0")
        self.assertGreater(len(res["alertas"]), 0)


if __name__ == "__main__":
    unittest.main()
