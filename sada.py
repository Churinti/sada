import torch
import numpy as np
import tree_sitter_python as tspy
from tree_sitter import Language, Parser
from transformers import AutoTokenizer, AutoModel

class AnalisadorSemanticoAdaptativo:
    def __init__(self):
        # Inicialização do Parser Sintático
        self.py_language = Language(tspy.language())
        self.parser = Parser(self.py_language)
        
        # Inicialização dos Componentes de IA (CodeBERT)
        self.model_name = "microsoft/codebert-base"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        
    def executar_pipeline(self, codigo_texto, id_origem, id_destino):
        codigo_bytes = bytes(codigo_texto, "utf8")
        tree = self.parser.parse(codigo_bytes)
        
        # 1. Execução do MapeamentoASTToken
        inputs = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt")
        offsets = inputs["offset_mapping"].tolist()
        tokens_nomes = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        mapa_ast_token = self._gerar_mapeamento_ast(tree.root_node, offsets)
        
        if id_origem not in mapa_ast_token or id_destino not in mapa_ast_token:
            return {"status": "ERRO", "mensagem": "Identificadores ausentes na árvore."}
            
        # 2. Execução da ExtracaoPesosAtencao (Inferência única e otimizada)
        with torch.no_grad():
            outputs = self.model(**{k: v for k, v in inputs.items() if k != "offset_mapping"}, output_attentions=True)
        
        indices_origem = mapa_ast_token[id_origem]["tokens_indices"]
        indices_destino = mapa_ast_token[id_destino]["tokens_indices"]
        
        pesos_por_camada = []
        for camada_tensor in outputs.attentions:
            # Média das 12 cabeças de atenção da camada
            matriz_media = camada_tensor.mean(dim=1)[0] 
            
            soma, contagem = 0.0, 0
            for src in indices_origem:
                for dst in indices_destino:
                    soma += matriz_media[src, dst].item()
                    contagem += 1
            pesos_por_camada.append(soma / contagem if contagem > 0 else 0)
            
        # 3. Execução do ThresholdingCodeSmellDetection via IQR
        alertas, limiar = self._detectar_outliers_iqr(pesos_por_camada)
        
        return {
            "status": "SUCESSO",
            "pesos_camadas": pesos_por_camada,
            "limiar_dinamico": limiar,
            "alertas_disparados": alertas
        }
        
    def _gerar_mapeamento_ast(self, root_node, offsets):
        mapeamento = {}
        def visitar(node):
            if node.type == "identifier":
                ast_inicio, ast_fim = node.start_byte, node.end_byte
                nome = node.text.decode('utf8')
                
                tokens_indices = []
                for idx, (tok_inicio, tok_fim) in enumerate(offsets):
                    if tok_inicio == 0 and tok_fim == 0:
                        continue
                    if tok_inicio >= ast_inicio and tok_fim <= ast_fim:
                        tokens_indices.append(idx)
                if tokens_indices:
                    mapeamento[nome] = {"tokens_indices": tokens_indices}
            for child in node.children:
                visitar(child)
        visitar(root_node)
        return mapeamento

    def _detectar_outliers_iqr(self, pesos, fator_rigor=1.5):
        pesos_array = np.array(pesos)
        q25, q75 = np.percentile(pesos_array, [25, 75])
        iqr = q75 - q25
        limiar_dinamico = q75 + (fator_rigor * iqr)
        
        alertas = []
        media_base = np.mean(pesos_array)
        for camada, peso in enumerate(pesos):
            if peso > limiar_dinamico and peso > media_base:
                alertas.append({
                    "camada": camada + 1,
                    "peso_atencao": peso,
                    "mensagem": "ALERTA: Alto acoplamento/dependência contextual detectada."
                })
        return alertas, limiar_dinamico