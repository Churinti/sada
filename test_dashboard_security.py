import os
import tempfile
import unittest

os.environ["SADA_DASHBOARD_ONLY"] = "1"

import sqlalchemy
from sqlalchemy.orm import sessionmaker

import dashboard.database.schema as schema

_DB_DIR = tempfile.mkdtemp()
_ENGINE = sqlalchemy.create_engine(
    f"sqlite:///{os.path.join(_DB_DIR, 'test_dashboard.db')}",
    connect_args={"check_same_thread": False},
)
schema.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_ENGINE)

from fastapi.testclient import TestClient  # noqa: E402
from dashboard.app import app  # noqa: E402


class TestDashboardSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        schema.Base.metadata.drop_all(_ENGINE)
        schema.Base.metadata.create_all(_ENGINE)
        self.client.cookies.clear()
        os.environ["SADA_AUTH_REQUIRED"] = "1"

    def tearDown(self):
        os.environ["SADA_AUTH_REQUIRED"] = "0"
        self.client.cookies.clear()

    def _registrar(self, username="admin1", password="senha12345", **extra):
        return self.client.post(
            "/api/auth/register",
            json={"username": username, "password": password, **extra},
        )

    def _login(self, username="admin1", password="senha12345"):
        return self.client.post(
            "/api/auth/login",
            json={"username": username, "password": password},
        )

    def test_rotas_legadas_exigem_sessao_com_auth(self):
        for path in ("/api/history", "/api/reports", "/api/analytics/timeline"):
            self.assertEqual(self.client.get(path).status_code, 401, path)
        r = self.client.post("/api/analyze", json={"codigo": "x = 1"})
        self.assertEqual(r.status_code, 401)

    def test_registro_ignora_role_e_valida_campos(self):
        r = self._registrar(role="admin")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["role"], "admin")
        r = self._registrar("evil", role="admin")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["role"], "viewer")
        self.assertEqual(self._registrar("x", "12345678").status_code, 400)
        self.assertEqual(self._registrar("user2", "123").status_code, 400)

    def test_login_logout_sessao(self):
        self._registrar()
        r = self._login()
        self.assertEqual(r.status_code, 200)
        self.assertIn("sada_session", r.cookies)
        self.assertEqual(self.client.get("/api/history").status_code, 200)
        self.assertEqual(self.client.post("/api/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/api/history").status_code, 401)

    def test_pooling_invalido_retorna_422(self):
        self._registrar()
        self._login()
        r = self.client.post("/api/analyze", json={"codigo": "x = 1", "pooling": "attention"})
        self.assertEqual(r.status_code, 422)

    def test_slug_normalizado(self):
        self._registrar()
        self._login()
        r = self.client.post(
            "/api/projects",
            json={"name": "Meu Projeto", "slug": "../Fora Da Rota"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["slug"], "fora-da-rota")

    def test_ingest_payload_grande_retorna_413(self):
        self._registrar()
        self._login()
        self.client.post("/api/projects", json={"name": "Proj"})
        big = {"alertas": [{"origem": "a", "destino": "b", "mensagem": "x" * (11 * 1024 * 1024)}]}
        r = self.client.post(
            "/api/scans/ingest",
            json={"project_slug": "proj", "report": big},
        )
        self.assertEqual(r.status_code, 413)

    def test_modo_sem_auth_continua_aberto(self):
        os.environ["SADA_AUTH_REQUIRED"] = "0"
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/reports").status_code, 200)
        self.assertEqual(self.client.get("/api/history").status_code, 200)
        r = self.client.post("/api/analyze", json={"codigo": "x = 1"})
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
