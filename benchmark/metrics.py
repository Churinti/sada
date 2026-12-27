import numpy as np

class BenchmarkMetrics:
    @staticmethod
    def calcular_matriz_confusao(tp, fp, fn, tn):
        """
        Computa métricas clássicas de classificação binária.
        """
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "accuracy": float(accuracy),
            "specificity": float(specificity),
            "false_positive_rate": float(1.0 - specificity),
            "false_negative_rate": float(1.0 - recall)
        }

    @staticmethod
    def calcular_sddr(dependencias_detectadas, dependencias_reais):
        """
        Semantic Dependency Detection Rate (SDDR)
        SDDR = dependencias_semanticas_detectadas / dependencias_semanticas_reais
        """
        intersection = set(dependencias_detectadas).intersection(set(dependencias_reais))
        if len(dependencias_reais) == 0:
            return 1.0
        return float(len(intersection) / len(dependencias_reais))

    @staticmethod
    def calcular_cpi(nos_ast_preservados, total_nos_ast):
        """
        Context Preservation Index (CPI)
        Calcula o percentual de nós da AST estruturalmente alinhados que foram mapeados
        corretamente sem sofrer fragmentação ou truncamento pelo modelo.
        """
        if total_nos_ast == 0:
            return 1.0
        return float(nos_ast_preservados / total_nos_ast)
