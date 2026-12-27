# Amostra Limpa: Baixo acoplamento e responsabilidade única
class CalculadoraPrecos:
    def __init__(self, margem_lucro):
        self.margem = margem_lucro

    def obter_preco_venda(self, custo_base):
        return custo_base * (1.0 + self.margem)

class LoggerServico:
    @staticmethod
    def log_transacao(mensagem):
        print(f"[INFO] Log de Auditoria: {mensagem}")
