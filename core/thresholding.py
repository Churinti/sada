import numpy as np

class ThresholdDetector:
    @staticmethod
    def detectar_outliers_iqr(pesos, f_rigor=1.5):
        """
        Determina o limiar adaptativo dinâmico por Amplitude Interquartil (IQR)
        e retorna alertas se os pesos ultrapassarem o limiar e a média global.
        """
        pesos_array = np.array(pesos)
        if len(pesos_array) == 0:
            return [], 0.0
            
        q25, q75 = np.percentile(pesos_array, [25, 75])
        iqr = q75 - q25
        limiar_dinamico = q75 + (f_rigor * iqr)
        
        media_global = np.mean(pesos_array)
        alertas = []
        
        for camada, peso in enumerate(pesos):
            if peso > limiar_dinamico and peso > media_global:
                alertas.append({
                    "camada": camada + 1,
                    "peso_atencao": float(peso),
                    "mensagem": "Detecção de proximidade semântica excessiva (Possível Acoplamento Oculto)."
                })
                
        return alertas, float(limiar_dinamico)
