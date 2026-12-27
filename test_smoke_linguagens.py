import unittest
from core import AnalisadorSemanticoAdaptativo


SNIPPETS = {
    "python": ("a.py", "def f(x, y):\n    z = x + y\n    return z\n"),
    "java": ("A.java", "public class A {\n  int x, y;\n  public int sum() { return x + y; }\n}\n"),
    "typescript": ("a.ts", "function f(x: number, y: number): number { const z = x + y; return z; }\n"),
    "javascript": ("a.js", "function f(x, y) { const z = x + y; return z; }\n"),
    "go": ("a.go", "package main\nfunc f(x, y int) int { z := x + y; return z }\n"),
}


class TestSmokeLinguagens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analisador = AnalisadorSemanticoAdaptativo(use_gpu=False)

    def _rodar(self, lang):
        nome, codigo = SNIPPETS[lang]
        return self.analisador.executar_pipeline(codigo, arquivo_alvo=nome, language=lang)

    def test_python(self):
        res = self._rodar("python")
        self.assertEqual(res["linguagem"], "python")
        self.assertEqual(res["versao_schema"], "1.0")

    def test_java(self):
        res = self._rodar("java")
        self.assertEqual(res["linguagem"], "java")
        self.assertEqual(res["versao_schema"], "1.0")

    def test_typescript(self):
        res = self._rodar("typescript")
        self.assertEqual(res["linguagem"], "typescript")
        self.assertEqual(res["versao_schema"], "1.0")

    def test_javascript(self):
        res = self._rodar("javascript")
        self.assertEqual(res["linguagem"], "javascript")
        self.assertEqual(res["versao_schema"], "1.0")

    def test_go(self):
        res = self._rodar("go")
        self.assertEqual(res["linguagem"], "go")
        self.assertEqual(res["versao_schema"], "1.0")

    def test_estrutura_comum(self):
        for lang in SNIPPETS:
            res = self._rodar(lang)
            self.assertIsInstance(res["threshold_dinamico"], float)
            self.assertIsInstance(res["alertas"], list)
            self.assertIsInstance(res["grafo"]["nos"], list)


if __name__ == "__main__":
    unittest.main()
