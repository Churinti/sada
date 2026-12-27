import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

from .attention import AttentionAggregator
from .ast_mapping import ASTMapping
from .thresholding import ThresholdDetector
from .graph_builder import GraphBuilder
from .caching import SemanticCache


def _detectar_dispositivo(preferencia=None):
    """Detecta o dispositivo de inferencia (cuda > mps > cpu)."""
    if preferencia:
        return torch.device(preferencia)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AnalisadorSemanticoAdaptativo:
    def __init__(self, cache_dir=".cache", language="python", device=None, use_gpu=True, quantize=False, model_name=None):
        import os as _os
        if model_name is None:
            model_name = _os.environ.get("SADA_MODEL", "microsoft/codebert-base")
        self.language = language
        self.ast_mapper = ASTMapping(language=language)
        self.quantize = bool(quantize)
        self.model_name = model_name
        self.cache = SemanticCache(cache_dir=cache_dir)

        if self.quantize:
            self.device = torch.device("cpu")
        elif device is not None:
            self.device = _detectar_dispositivo(device)
        elif use_gpu:
            self.device = _detectar_dispositivo(None)
        else:
            self.device = torch.device("cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError(
                f"Modelo '{self.model_name}' nao possui tokenizer fast (use_fast=True). "
                "O pipeline requer return_offsets_mapping=True."
            )
        try:
            self.model = AutoModel.from_pretrained(self.model_name, attn_implementation="eager")
        except TypeError:
            self.model = AutoModel.from_pretrained(self.model_name)
        # validacao de attentions
        try:
            _enc = self.tokenizer("def f(x): return x", return_tensors="pt")
            with torch.no_grad():
                _out = self.model(**_enc, output_attentions=True)
            if getattr(_out, "attentions", None) is None:
                raise RuntimeError("Modelo nao retorna attentions.")
        except Exception as e:
            raise RuntimeError(
                f"Modelo '{self.model_name}' incompativel: {e}. "
                "Use encoders compatíveis (microsoft/codebert-base, microsoft/graphcodebert-base, "
                "huggingface/CodeBERTa-small-v1, microsoft/unixcoder-base)."
            )
        cfg = getattr(self.model, "config", None)
        max_pos = getattr(cfg, "max_position_embeddings", 512) if cfg is not None else 512
        self.max_seq_len = min(512, max_pos if max_pos else 512)
        if self.quantize and self.device.type == "cpu":
            import torch as _t
            try:
                _t.ao.quantization.quantize_dynamic(
                    self.model, {_t.nn.Linear}, dtype=_t.qint8
                )
            except Exception as e:
                import sys as _sys
                print(f"[⚙️ AVISO] Quantizacao INT8 falhou: {e}", file=_sys.stderr)
        self.model.eval()
        self.model.to(self.device)

    def executar_pipeline(self, codigo_texto, arquivo_alvo="codigo.py", pooling_method="mean", f_rigor=1.5, language=None):
        if language is not None and language != self.language:
            self.language = language
            self.ast_mapper = ASTMapping(language=language)

        # Tokenizacao unica reutilizada para offsets, modelo e lista de tokens
        enc = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=self.max_seq_len)
        offsets = enc["offset_mapping"].tolist()[0]

        tree = self.ast_mapper.parse_codigo(codigo_texto)

        attentions, cached_offsets = self.cache.obter(codigo_texto, language=self.language, quantized=self.quantize, model_id=self.model_name)

        if attentions is None:
            inputs_modelo = {k: v for k, v in enc.items() if k != "offset_mapping"}
            inputs_modelo = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs_modelo.items()}
            with torch.no_grad():
                outputs = self.model(**inputs_modelo, output_attentions=True)

            attentions = torch.stack([camada.squeeze(0) for camada in outputs.attentions]).detach().cpu()
            self.cache.salvar(codigo_texto, attentions, offsets, language=self.language, quantized=self.quantize, model_id=self.model_name)
            offsets_uso = offsets
        else:
            offsets_uso = cached_offsets if cached_offsets is not None else offsets

        return self._executar_com_atencoes(
            codigo_texto, arquivo_alvo, pooling_method, f_rigor, attentions,
            offsets=offsets_uso, enc=enc, tree=tree,
        )

    def _executar_com_atencoes(self, codigo_texto, arquivo_alvo, pooling_method, f_rigor, attentions,
                               offsets=None, enc=None, tree=None):
        if enc is None:
            enc = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=self.max_seq_len)
        if offsets is None:
            offsets = enc["offset_mapping"].tolist()[0]
        if tree is None:
            tree = self.ast_mapper.parse_codigo(codigo_texto)

        mapa_ast = self.ast_mapper.gerar_mapeamento(tree.root_node, offsets)

        attentions = attentions.to(self.device) if torch.is_tensor(attentions) else attentions

        camadas_finais = attentions[8:]
        camada_media_finais = camadas_finais.mean(dim=0)
        matriz_semantica = AttentionAggregator.aggregate(camada_media_finais, method=pooling_method)

        pesos_por_camada_total = []
        for camada_idx in range(12):
            matriz_camada = AttentionAggregator.aggregate(attentions[camada_idx], method=pooling_method)
            pesos_por_camada_total.append(matriz_camada)

        arestas = []
        alertas = []
        nos_adicionados = set()
        identificadores = list(mapa_ast.keys())

        todos_pesos = []
        pesos_conexao_pares = {}

        for src in identificadores:
            for dst in identificadores:
                if src == dst:
                    continue
                indices_src = mapa_ast[src]["tokens_indices"]
                indices_dst = mapa_ast[dst]["tokens_indices"]

                pesos_tokens = []
                for s in indices_src:
                    for d in indices_dst:
                        if s < matriz_semantica.shape[0] and d < matriz_semantica.shape[1]:
                            pesos_tokens.append(matriz_semantica[s, d].item())

                if pesos_tokens:
                    peso_medio = float(np.mean(pesos_tokens))
                    todos_pesos.append(peso_medio)
                    pesos_conexao_pares[(src, dst)] = peso_medio

        _, limiar_dinamico = ThresholdDetector.detectar_outliers_iqr(todos_pesos, f_rigor=f_rigor)
        media_global = float(np.mean(todos_pesos)) if todos_pesos else 0.0

        for (src, dst), peso in pesos_conexao_pares.items():
            e_alerta = bool(peso > limiar_dinamico and peso > media_global)

            arestas.append({
                "origem": src,
                "destino": dst,
                "peso": peso,
                "alerta": e_alerta
            })

            nos_adicionados.add(src)
            nos_adicionados.add(dst)

            if e_alerta:
                maior_camada = 12
                maior_peso_camada = 0.0
                for c_idx in range(12):
                    c_matriz = pesos_por_camada_total[c_idx]
                    indices_src = mapa_ast[src]["tokens_indices"]
                    indices_dst = mapa_ast[dst]["tokens_indices"]
                    pesos_c = [c_matriz[s, d].item() for s in indices_src for d in indices_dst]
                    p_c_medio = float(np.mean(pesos_c)) if pesos_c else 0.0
                    if p_c_medio > maior_peso_camada:
                        maior_peso_camada = p_c_medio
                        maior_camada = c_idx + 1

                alertas.append({
                    "camada": maior_camada,
                    "origem": src,
                    "destino": dst,
                    "peso_atencao": peso,
                    "mensagem": "Detecção de proximidade semântica excessiva (Possível Acoplamento Oculto)."
                })

        G = GraphBuilder.build_networkx_graph(mapa_ast, matriz_semantica.detach().cpu() if torch.is_tensor(matriz_semantica) else matriz_semantica)
        metricas_grafo = GraphBuilder.extrair_metricas_grafo(G)

        offsets_tok = enc["offset_mapping"].tolist()[0]
        tokens_nomes = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
        tokens_lista = []
        for idx, token_nome in enumerate(tokens_nomes):
            tok_inicio, tok_fim = offsets_tok[idx]
            tipo_tok = "control" if (tok_inicio == 0 and tok_fim == 0) else "code"
            tokens_lista.append({
                "index": idx,
                "texto": token_nome,
                "tipo": tipo_tok
            })

        nos_lista = [{"id": nome, "tipo": info["tipo"]} for nome, info in mapa_ast.items() if nome in nos_adicionados]

        return {
            "versao_schema": "1.0",
            "modelo": self.model_name,
            "linguagem": self.language,
            "dispositivo": str(self.device),
            "arquivo_alvo": arquivo_alvo,
            "metodo_pooling": pooling_method,
            "threshold_dinamico": limiar_dinamico,
            "tokens": tokens_lista,
            "ast_mapeamento": mapa_ast,
            "grafo": {
                "nos": nos_lista,
                "arestas": arestas
            },
            "alertas": alertas,
            "metricas_adicionais": metricas_grafo
        }

    def executar_lote(self, itens, pooling_method="mean", f_rigor=1.5, language=None):
        if language is not None and language != self.language:
            self.language = language
            self.ast_mapper = ASTMapping(language=language)

        n = len(itens)
        cached = [None] * n
        missing = []

        for i, it in enumerate(itens):
            att, off = self.cache.obter(it["codigo"], language=self.language, quantized=self.quantize, model_id=self.model_name)
            if att is not None:
                cached[i] = (att, off)
            else:
                missing.append(i)

        if missing:
            codigos_missing = [itens[i]["codigo"] for i in missing]
            enc = self.tokenizer(
                codigos_missing,
                return_offsets_mapping=True,
                padding=True,
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            )
            enc_dev = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in enc.items()}
            with torch.no_grad():
                outputs = self.model(**{k: v for k, v in enc_dev.items() if k != "offset_mapping"}, output_attentions=True)
            stacked = torch.stack([camada for camada in outputs.attentions])  # (layers, batch, heads, seq, seq)

            for j, i in enumerate(missing):
                mask = enc["attention_mask"][j]
                seq_len = int(mask.sum().item())
                offsets_i = enc["offset_mapping"][j][:seq_len].detach().cpu().tolist()
                att_i = stacked[:, j, :, :seq_len, :seq_len].detach().cpu().contiguous()
                self.cache.salvar(itens[i]["codigo"], att_i, offsets_i, language=self.language, quantized=self.quantize, model_id=self.model_name)
                cached[i] = (att_i, offsets_i)

        resultados = []
        for i, it in enumerate(itens):
            att, off = cached[i]
            att = att.to(self.device) if torch.is_tensor(att) else att
            res = self._executar_com_atencoes(
                it["codigo"],
                it.get("arquivo_alvo", f"item_{i}.py"),
                pooling_method,
                f_rigor,
                att,
                offsets=off,
                enc=None,
            )
            resultados.append(res)
        return resultados
