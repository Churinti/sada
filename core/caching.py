import os
import hashlib
import logging
import torch
import json

class SemanticCache:
    def __init__(self, cache_dir=".cache"):
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)

    def _calcular_hash(self, codigo_texto, language="python", quantized=False, model_id="microsoft/codebert-base", backend="pytorch"):
        payload = f"{model_id}\\x00{backend}\\x00{language}\\x00{int(bool(quantized))}\\x00{codigo_texto}"
        return hashlib.sha256(payload.encode('utf-8')).hexdigest()

    def obter(self, codigo_texto, language="python", quantized=False, model_id="microsoft/codebert-base", backend="pytorch"):
        hash_code = self._calcular_hash(codigo_texto, language=language, quantized=quantized, model_id=model_id, backend=backend)
        path_attentions = os.path.join(self.cache_dir, f"{hash_code}_attentions.pt")
        path_offsets = os.path.join(self.cache_dir, f"{hash_code}_offsets.json")

        if os.path.exists(path_attentions) and os.path.exists(path_offsets):
            try:
                attentions = torch.load(path_attentions, map_location="cpu", weights_only=True)
                with open(path_offsets, "r", encoding="utf-8") as f:
                    offsets = json.load(f)
                return attentions, offsets
            except Exception as e:
                logging.warning("[SemanticCache] Falha ao carregar cache do disco: %s", e)
                return None, None
        return None, None

    def salvar(self, codigo_texto, attentions, offsets, language="python", quantized=False, model_id="microsoft/codebert-base", backend="pytorch"):
        try:
            hash_code = self._calcular_hash(codigo_texto, language=language, quantized=quantized, model_id=model_id, backend=backend)
            path_attentions = os.path.join(self.cache_dir, f"{hash_code}_attentions.pt")
            path_offsets = os.path.join(self.cache_dir, f"{hash_code}_offsets.json")

            torch.save(attentions, path_attentions)

            with open(path_offsets, "w", encoding="utf-8") as f:
                json.dump(offsets, f)
        except OSError as e:
            logging.warning("[SemanticCache] Falha ao gravar cache no disco: %s", e)
        except Exception as e:
            logging.warning("[SemanticCache] Erro inesperado ao salvar cache: %s", e)
