import torch
import numpy as np
import tree_sitter_python as tspy
from tree_sitter import Language, Parser
from transformers import AutoTokenizer, AutoModel

class AnalisadorSemanticoAdaptativo:
    def __init__(self):
        """
        Inicializa o ecossistema SADA carregando os bindings modernos
        do tree-sitter e o modelo Transformers CodeBERT de forma otimizada.
        """
        # Configuração estável do Parser Sintático
        self.py_language = Language(tspy.language())
        self.parser = Parser(self.py_language)
        
        # Configuração do Pipeline de Deep Learning Contextual
        self.model_name = "microsoft/codebert-base"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval() # Força o modo de inferência (desativa Dropout)
        
    def executar_pipeline(self, codigo_texto, id_origem, id_destino):
        """
        Executa o fluxo fim-a-fim de análise semântica integrando as camadas 
        sintáticas às matrizes de atenção do Transformer.
        """
        codigo_bytes = bytes(codigo_texto, "utf8")
        tree = self.parser.parse(codigo_bytes)
        
        # 1. MapeamentoASTToken: Alinhamento de offsets
        inputs = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt")
        offsets = inputs["offset_mapping"].tolist()
        
        mapa_ast_token = self._gerar_mapeamento_ast(tree.root_node, offsets)
        
        if id_origem not in mapa_ast_token or id_destino not in mapa_ast_token:
            return {
                "status": "ERRO", 
                "mensagem": f"Identificadores '{id_origem}' ou '{id_destino}' ausentes na árvore sintática lida."
            }
            
        # 2. Extração Otimizada das Matrizes de Atenção (Inferência única)
        inputs_modelo = {k: v for k, v in inputs.items() if k != "offset_mapping"}
        
        with torch.no_grad():
            outputs = self.model(**inputs_modelo, output_attentions=True)
            
        indices_origem = mapa_ast_token[id_origem]["tokens_indices"]
        indices_destino = mapa_ast_token[id_destino]["tokens_indices"]
        
        pesos_por_camada = []
        # Captura as matrizes de todas as 12 camadas do CodeBERT
        for camada_tensor in outputs.attentions:
            # Squeeze na dimensão do batch e calcula a média entre as 12 cabeças da camada
            matriz_media = camada_tensor.squeeze(0).mean(dim=0)
            
            soma, contagem = 0.0, 0
            for src in indices_origem:
                for dst in indices_destino:
                    soma += matriz_media[src, dst].item()
                    contagem += 1
            pesos_por_camada.append(soma / contagem if contagem > 0 else 0)
            
        # 3. Thresholding & Outlier Detection adaptativo via IQR
        alertas, limiar = self._detectar_outliers_iqr(pesos_por_camada)
        
        return {
            "status": "SUCESSO",
            "pesos_camadas": pesos_por_camada,
            "limiar_dinamico": limiar,
            "alertas_disparados": alertas
        }
        
    def _gerar_mapeamento_ast(self, root_node, offsets):
        """
        Varre recursivamente a árvore sintática gerada pelo compilador e 
        alinha os limites de bytes aos caracteres gerados pelo Tokenizer BPE.
        """
        mapeamento = {}
        
        def visitar(node):
            if node.type == "identifier":
                ast_inicio = node.start_byte
                ast_fim = node.end_byte
                nome_identificador = node.text.decode('utf8')
                
                tokens_indices = []
                for idx, (tok_inicio, tok_fim) in enumerate(offsets):
                    # Filtra tokens especiais de controle sintático do HuggingFace
                    if tok_inicio == 0 and tok_fim == 0:
                        continue
                    # Avalia a interseção do token com o nó lógico
                    if tok_inicio >= ast_inicio and tok_fim <= ast_fim:
                        tokens_indices.append(idx)
                        
                if tokens_indices:
                    mapeamento[nome_identificador] = {"tokens_indices": tokens_indices}
                    
            for child in node.children:
                visitar(child)
                
        visitar(root_node)
        return mapeamento

    def _detectar_outliers_iqr(self, pesos, f_rigor=1.5):
        """
        Determina anomalias de acoplamento contextual calculando o 
        limiar dinâmico por Amplitude Interquartil (IQR).
        """
        pesos_array = np.array(pesos)
        q25, q75 = np.percentile(pesos_array, [25, 75])
        iqr = q75 - q25
        limiar_dinamico = q75 + (f_rigor * iqr)
        
        alertas = []
        media_global = np.mean(pesos_array)
        
        for camada, peso in enumerate(pesos):
            # O peso deve superar o limiar adaptativo do arquivo e a média global de atenção
            if peso > limiar_dinamico and peso > media_global:
                alertas.append({
                    "camada": camada + 1,
                    "peso_atencao": peso,
                    "mensagem": "Detecção de proximidade semântica excessiva (Possível Acoplamento Oculto)."
                })
        return alertas, limiar_dinamico
