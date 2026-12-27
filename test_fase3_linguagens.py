import os
import subprocess
import sys
import tempfile
import unittest

CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
PYTHON = sys.executable


def _run_cli(code, ext):
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "sample" + ext)
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        r = subprocess.run(
            [PYTHON, CLI, src, "--json"],
            capture_output=True, text=True, cwd=os.path.dirname(CLI),
        )
        assert r.returncode == 0, r.stderr
        s = r.stdout
        i = s.find("[\n  {")
        import json
        data = json.loads(s[i:])
        return data[0]


class TestFase3Linguagens(unittest.TestCase):
    def test_rust(self):
        code = "struct Usuario {\n    nome: String,\n}\n\nfn processar(usuario: Usuario) -> bool {\n    let ativo = true;\n    ativo\n}\n"
        res = _run_cli(code, ".rs")
        self.assertEqual(res["linguagem"], "rust")
        self.assertEqual(res["ast_mapeamento"].get("processar", {}).get("tipo"), "function")
        self.assertEqual(res["ast_mapeamento"].get("Usuario", {}).get("tipo"), "class")

    def test_csharp(self):
        code = "class UsuarioService {\n    bool Ativo { get; set; }\n\n    bool Processar(Usuario usuario) {\n        var ativo = true;\n        return ativo;\n    }\n}\n"
        res = _run_cli(code, ".cs")
        self.assertEqual(res["linguagem"], "csharp")
        self.assertEqual(res["ast_mapeamento"].get("UsuarioService", {}).get("tipo"), "class")
        self.assertEqual(res["ast_mapeamento"].get("Processar", {}).get("tipo"), "function")

    def test_cpp(self):
        code = "namespace app {\nstruct Usuario {\n    std::string nome;\n};\n\nbool processar(const Usuario& usuario) {\n    bool ativo = true;\n    return ativo;\n}\n}\n"
        res = _run_cli(code, ".cpp")
        self.assertEqual(res["linguagem"], "cpp")
        self.assertEqual(res["ast_mapeamento"].get("processar", {}).get("tipo"), "function")
        self.assertEqual(res["ast_mapeamento"].get("Usuario", {}).get("tipo"), "class")

    def test_detectar_extensoes(self):
        from core.ast_mapping import ASTMapping
        self.assertEqual(ASTMapping.detectar_por_extensao("a.rs"), "rust")
        self.assertEqual(ASTMapping.detectar_por_extensao("a.cs"), "csharp")
        self.assertEqual(ASTMapping.detectar_por_extensao("a.cpp"), "cpp")
        self.assertEqual(ASTMapping.detectar_por_extensao("a.cc"), "cpp")
        self.assertEqual(ASTMapping.detectar_por_extensao("a.cxx"), "cpp")
        self.assertEqual(ASTMapping.detectar_por_extensao("a.hpp"), "cpp")


if __name__ == "__main__":
    unittest.main()
