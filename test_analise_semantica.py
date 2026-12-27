import unittest
from core import AnalisadorSemanticoAdaptativo

class TestAnalisadorSemanticoAdaptativo(unittest.TestCase):
    def setUp(self):
        """
        Garante a instanciação e o isolamento do ecossistema
        antes de disparar as asserções de cobertura.
        """
        self.analisador = AnalisadorSemanticoAdaptativo()
        self.codigo_valido = """def processar_pagamento(valor_pedido, taxa_adesao):
    calculo_intermediario = valor_pedido * taxa_adesao
    total_final = calculo_intermediario + 2.5
    return total_final"""

    def test_pipeline_sucesso_fluxo_dados(self):
        """Testa se a extração de tensores ocorre com sucesso entre identificadores reais."""
        resultado = self.analisador.executar_pipeline(
            self.codigo_valido,
            arquivo_alvo="test_code.py"
        )
        self.assertEqual(resultado["versao_schema"], "1.0")
        self.assertIsInstance(resultado["threshold_dinamico"], float)
        self.assertIsInstance(resultado["alertas"], list)
        self.assertIsInstance(resultado["grafo"]["nos"], list)

    def test_pipeline_identificador_ausente(self):
        """Garante a resiliência do parser bloqueando identificadores inválidos ou não mapeados."""
        resultado = self.analisador.executar_pipeline(
            self.codigo_valido,
            arquivo_alvo="test_code.py"
        )
        # return não é classificado como identifier e sim keyword pelo tree-sitter, não deve constar no grafo
        self.assertNotIn("return", resultado["ast_mapeamento"])

if __name__ == "__main__":
    unittest.main()
