import os
import unittest
from core import AnalisadorSemanticoAdaptativo
from core import notifications


class TestGpuLoteNotificacoes(unittest.TestCase):
    def setUp(self):
        self.codigo = "def f(x, y):\n    return x + y\n"

    def test_cpu_device(self):
        analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)
        self.assertEqual(str(analisador.device), "cpu")
        res = analisador.executar_pipeline(self.codigo, arquivo_alvo="cpu.py")
        self.assertEqual(res["dispositivo"], "cpu")

    def test_auto_device(self):
        analisador = AnalisadorSemanticoAdaptativo()
        res = analisador.executar_pipeline(self.codigo, arquivo_alvo="auto.py")
        self.assertIn(res["dispositivo"], ("cpu", "cuda", "mps"))

    def test_executar_lote(self):
        analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)
        itens = [
            {"codigo": "def a(x): return x + 1", "arquivo_alvo": "a.py"},
            {"codigo": "def b(y): return y * 2", "arquivo_alvo": "b.py"},
        ]
        resultados = analisador.executar_lote(itens)
        self.assertEqual(len(resultados), 2)
        self.assertEqual(resultados[0]["arquivo_alvo"], "a.py")
        self.assertEqual(resultados[1]["arquivo_alvo"], "b.py")
        for r in resultados:
            self.assertEqual(r["versao_schema"], "1.0")

    def test_notificacoes_sem_env(self):
        # Garante que sem configuracao nao envia e retorna False
        for k in ("SADA_SLACK_WEBHOOK_URL", "SADA_SMTP_HOST", "SADA_SMTP_TO"):
            os.environ.pop(k, None)
        res = {"arquivo_alvo": "x.py", "linguagem": "python", "alertas": [],
               "metricas_adicionais": {"num_nos": 1, "num_arestas": 0},
               "threshold_dinamico": 0.01}
        out = notifications.notificar(res, slack=True, email=True)
        self.assertFalse(out.get("slack", True))
        self.assertFalse(out.get("email", True))

    def test_resumo_notificacao(self):
        res = {"arquivo_alvo": "x.py", "linguagem": "python", "alertas": [],
               "metricas_adicionais": {"num_nos": 1, "num_arestas": 0},
               "threshold_dinamico": 0.01}
        texto = notifications._resumo(res)
        self.assertIn("x.py", texto)


if __name__ == "__main__":
    unittest.main()
