import unittest

from core import AnalisadorSemanticoAdaptativo


class TestOffsetsAcentos(unittest.TestCase):
    def test_comentario_acentuado_antes_identificador(self):
        # Comentario com acentos antes de um identificador (multibyte antes do token)
        codigo = (
            "# análise semântica: função com acentuação\n"
            "def calcular_total(valor, taxa):\n"
            "    resultado = valor * taxa\n"
            "    return resultado\n"
        )
        analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)
        res = analisador.executar_pipeline(codigo, arquivo_alvo="acentos.py", language="python")

        mapa = res["ast_mapeamento"]
        # O identificador 'calcular_total' deve estar mapeado
        self.assertIn("calcular_total", mapa, "identificador ausente no mapeamento")

        info = mapa["calcular_total"]
        dados = codigo.encode("utf-8")
        # start_byte deve ser o byte offset real do identificador
        esperado = dados.find(b"calcular_total")
        self.assertEqual(
            info["start_byte"], esperado,
            f"start_byte {info['start_byte']} != esperado {esperado}",
        )

        # Linha derivada a partir de bytes deve ser a linha real (2)
        linha = dados[: info["start_byte"]].count(b"\n") + 1
        self.assertEqual(linha, 2, f"linha derivada {linha} != 2")

        # tokens_indices nao deve estar vazio
        self.assertTrue(info["tokens_indices"], "tokens_indices vazio")

    def test_cache_hit_preserva_bytes(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            a1 = AnalisadorSemanticoAdaptativo(use_gpu=False, cache_dir=d)
            codigo = (
                "# comentário com ação e naïve\n"
                "def processar(dados):\n"
                "    return dados\n"
            )
            r1 = a1.executar_pipeline(codigo, arquivo_alvo="c.py", language="python")

            # Segunda execucao: cache hit (offsets antigos em chars -> deve converter)
            a2 = AnalisadorSemanticoAdaptativo(use_gpu=False, cache_dir=d)
            r2 = a2.executar_pipeline(codigo, arquivo_alvo="c.py", language="python")

            info1 = r1["ast_mapeamento"]["processar"]
            info2 = r2["ast_mapeamento"]["processar"]
            dados = codigo.encode("utf-8")
            esperado = dados.find(b"processar")
            self.assertEqual(info2["start_byte"], esperado)
            self.assertEqual(info1["start_byte"], info2["start_byte"])


if __name__ == "__main__":
    unittest.main()
