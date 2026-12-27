# Amostra de Code Smell: Lista de parâmetros longa e alta entropia de dados
def processar_pedido_detalhado(id_cliente, nome_cliente, email_cliente, logradouro, numero_casa, cep, valor_bruto, desconto_aplicado, taxa_frete):
    # Data Clump / Long Parameter List
    cliente_valido = len(nome_cliente) > 3 and "@" in email_cliente
    endereco_valido = len(cep) == 8
    
    total = (valor_bruto - desconto_aplicado) + taxa_frete
    if cliente_valido and endereco_valido:
        return f"Pedido de {id_cliente} processado com sucesso. Total: {total}"
    return "Falha de processamento"
