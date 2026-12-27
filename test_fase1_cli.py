import json
import os
import subprocess
import sys
import tempfile
import unittest

CLI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
PYTHON = sys.executable


class TestFase1CLI(unittest.TestCase):
    def _run(self, args, cwd=None):
        return subprocess.run(
            [PYTHON, CLI] + args,
            capture_output=True, text=True, cwd=cwd,
        )

    def test_gate_falha_acima_limite(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write("def f(x, y):\n    z = x + y\n    return z\n")
            r = self._run([src, "--max-alertas", "0"])
            self.assertEqual(r.returncode, 1)
            self.assertIn("FALHOU", r.stdout + r.stderr)

    def test_sarif_estrutura(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write("def f(x, y):\n    z = x + y\n    return z\n")
            sarif_path = os.path.join(d, "out.sarif")
            r = self._run([src, "--sarif", sarif_path])
            self.assertIn(r.returncode, (0, 1))
            self.assertTrue(os.path.exists(sarif_path))
            with open(sarif_path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["version"], "2.1.0")
            self.assertGreaterEqual(len(data["runs"][0]["results"]), 0)
            for res in data["runs"][0]["results"]:
                region = res["locations"][0]["physicalLocation"]["region"]
                self.assertGreaterEqual(region["startLine"], 1)
                self.assertGreaterEqual(region["startColumn"], 1)
                uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
                self.assertNotIn("\\\\", uri)

    def test_git_diff_filtra(self):
        with tempfile.TemporaryDirectory() as d:
            repo = os.path.join(d, "repo")
            os.makedirs(repo)
            subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True, capture_output=True)
            with open(os.path.join(repo, "a.py"), "w", encoding="utf-8") as f:
                f.write("def f(x): return x\n")
            with open(os.path.join(repo, "B.java"), "w", encoding="utf-8") as f:
                f.write("class A{}\n")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
            # altera a.py, deleta B.java, adiciona md
            with open(os.path.join(repo, "a.py"), "w", encoding="utf-8") as f:
                f.write("def f(x, y): return x + y\n")
            os.remove(os.path.join(repo, "B.java"))
            with open(os.path.join(repo, "c.md"), "w", encoding="utf-8") as f:
                f.write("# md\n")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "pr"], cwd=repo, check=True, capture_output=True)
            r = self._run([repo, "--git-diff", "HEAD~1"], cwd=repo)
            self.assertEqual(r.returncode, 0)
            # deve ter analisado apenas a.py
            self.assertIn("a.py", r.stdout)
            self.assertNotIn("B.java", r.stdout)
            self.assertNotIn("c.md", r.stdout)


if __name__ == "__main__":
    unittest.main()
