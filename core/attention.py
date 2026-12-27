import torch
import numpy as np

class AttentionAggregator:
    @staticmethod
    def aggregate(camada_tensor, method="mean"):
        """
        Agrega as cabeças de atenção de uma camada (shape: [num_heads, seq_len, seq_len])
        em uma única matriz de atenção (shape: [seq_len, seq_len]).
        
        Métodos:
        - "mean": Média aritmética simples.
        - "max": Peso máximo observado entre todas as cabeças.
        - "entropy": Ponderação onde cabeças com menor entropia de Shannon (maior foco)
                     recebem pesos proporcionalmente maiores.
        """
        if method == "mean":
            return camada_tensor.mean(dim=0)
            
        elif method == "max":
            return camada_tensor.max(dim=0).values
            
        elif method == "entropy":
            # shape: [num_heads, seq_len, seq_len]
            # Adiciona epsilon para evitar log(0)
            eps = 1e-9
            probs = camada_tensor + eps
            # Normaliza para garantir distribuição de probabilidade estocástica por linha
            probs = probs / probs.sum(dim=-1, keepdim=True)
            
            # Entropia por linha em cada cabeça: [num_heads, seq_len]
            entropy = -(probs * torch.log(probs)).sum(dim=-1)
            
            # Peso da cabeça é inversamente proporcional à entropia (menor entropia = mais focada/menos uniforme)
            # Evita divisão por zero
            inv_entropy = 1.0 / (entropy + eps)
            weights = inv_entropy / inv_entropy.sum(dim=0, keepdim=True) # Normaliza entre as cabeças: [num_heads, seq_len]
            
            # Expande pesos para multiplicar a matriz de atenção correspondente
            # shape do peso expandido: [num_heads, seq_len, 1]
            weights = weights.unsqueeze(-1)
            
            # Combinação linear ponderada
            aggregated = (camada_tensor * weights).sum(dim=0)
            return aggregated
            
        else:
            # Fallback para média
            return camada_tensor.mean(dim=0)
