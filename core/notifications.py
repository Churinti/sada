import os
import json
import smtplib
import urllib.request
import urllib.error
from email.message import EmailMessage

SLACK_WEBHOOK_ENV = "SADA_SLACK_WEBHOOK_URL"
SMTP_HOST_ENV = "SADA_SMTP_HOST"
SMTP_PORT_ENV = "SADA_SMTP_PORT"
SMTP_USER_ENV = "SADA_SMTP_USER"
SMTP_PASS_ENV = "SADA_SMTP_PASS"
SMTP_TO_ENV = "SADA_SMTP_TO"


def _resumo(resultado):
    alertas = resultado.get("alertas", [])
    linhas = [
        f"SADA - {resultado.get('arquivo_alvo', 'codigo')}",
        f"Linguagem: {resultado.get('linguagem', 'n/a')}",
        f"Alertas: {len(alertas)}",
        f"Nos: {resultado.get('metricas_adicionais', {}).get('num_nos', 0)}",
        f"Arestas: {resultado.get('metricas_adicionais', {}).get('num_arestas', 0)}",
        f"Threshold IQR: {resultado.get('threshold_dinamico', 0):.6f}",
    ]
    if alertas:
        linhas.append("Top alertas:")
        for a in alertas[:5]:
            linhas.append(f"  - {a.get('origem')} -> {a.get('destino')} (peso {a.get('peso_atencao', 0):.5f}, camada {a.get('camada')})")
    return "\n".join(linhas)


def enviar_slack(resultado, webhook_url=None):
    url = webhook_url or os.environ.get(SLACK_WEBHOOK_ENV)
    if not url:
        return False
    payload = {"text": _resumo(resultado)}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return 200 <= resp.status < 300
    except urllib.error.URLError:
        return False


def enviar_email(resultado, host=None, port=None, user=None, password=None, to_addr=None):
    host = host or os.environ.get(SMTP_HOST_ENV)
    if not host:
        return False
    port = int(port or os.environ.get(SMTP_PORT_ENV, "587"))
    user = user or os.environ.get(SMTP_USER_ENV)
    password = password or os.environ.get(SMTP_PASS_ENV)
    to_addr = to_addr or os.environ.get(SMTP_TO_ENV)
    if not to_addr:
        return False

    msg = EmailMessage()
    msg["Subject"] = f"SADA: {len(resultado.get('alertas', []))} alertas em {resultado.get('arquivo_alvo', 'codigo')}"
    msg["From"] = user or "sada@localhost"
    msg["To"] = to_addr
    msg.set_content(_resumo(resultado))

    try:
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.starttls()
            if user and password:
                server.login(user, password)
            server.send_message(msg)
        return True
    except Exception:
        return False


def notificar(resultado, slack=True, email=True):
    """Envia notificacoes conforme variaveis de ambiente configuradas."""
    resultados = {}
    if slack:
        resultados["slack"] = enviar_slack(resultado)
    if email:
        resultados["email"] = enviar_email(resultado)
    return resultados
