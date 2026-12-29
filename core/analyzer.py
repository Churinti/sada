import gc
import os
import re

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


def _normalizar_backend(backend):
    if backend is None:
        backend = os.environ.get("SADA_BACKEND", "pytorch")
    backend = str(backend).strip().lower()
    if backend not in ("pytorch", "onnx"):
        raise ValueError(
            f"Backend invalido: '{backend}'. Use 'pytorch' ou 'onnx' (ou defina SADA_BACKEND)."
        )
    return backend


class _AttnOnnxWrapper(torch.nn.Module):
    """Wrapper de export: devolve as atencoes empilhadas [layers, batch, heads, seq, seq]."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True,
        )
        return torch.stack(out.attentions, dim=0)


class AnalisadorSemanticoAdaptativo:
    def __init__(self, cache_dir=".cache", language="python", device=None, use_gpu=True,
                 quantize=False, model_name=None, backend=None, onnx_dir=None):
        if model_name is None:
            model_name = os.environ.get("SADA_MODEL", "microsoft/codebert-base")
        self.language = language
        self.ast_mapper = ASTMapping(language=language)
        self.quantize = bool(quantize)
        self.model_name = model_name
        self.backend = _normalizar_backend(backend)
        self.cache = SemanticCache(cache_dir=cache_dir)
        self.onnx_dir = onnx_dir or os.path.join(cache_dir, "onnx")

        if self.quantize or self.backend == "onnx":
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

        self.model = None
        self._onnx_session = None
        if self.backend == "onnx":
            self._preparar_onnx()
            try:
                from transformers import AutoConfig
                cfg = AutoConfig.from_pretrained(self.model_name)
            except Exception:
                cfg = None
        else:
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
            self.model.eval()
            self.model.to(self.device)
            if self.quantize and self.device.type == "cpu":
                try:
                    torch.ao.quantization.quantize_dynamic(
                        self.model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                except Exception as e:
                    import sys as _sys
                    print(f"[⚙️ AVISO] Quantizacao INT8 falhou: {e}", file=_sys.stderr)

        max_pos = getattr(cfg, "max_position_embeddings", 512) if cfg is not None else 512
        self.max_seq_len = min(512, max_pos if max_pos else 512)

    # ------------------------------------------------------------------
    # Backend ONNX (Fase 4): export lazy + QInt8 opt-in
    # ------------------------------------------------------------------
    def _slug_modelo(self):
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.model_name).strip("_")

    def _caminho_onnx(self, quantized=False):
        nome = "model_qint8.onnx" if quantized else "model.onnx"
        return os.path.join(self.onnx_dir, self._slug_modelo(), nome)

    def _exportar_fp32_onnx(self, destino):
        import onnx
        from transformers import AutoModel as _AutoModel

        os.makedirs(os.path.dirname(destino), exist_ok=True)
        try:
            modelo = _AutoModel.from_pretrained(self.model_name, attn_implementation="eager")
        except TypeError:
            modelo = _AutoModel.from_pretrained(self.model_name)
        modelo.eval()
        wrapper = _AttnOnnxWrapper(modelo)
        wrapper.eval()

        tokens = self.tokenizer(
            "def f(x): return x + 1",
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        input_ids = tokens["input_ids"].long()
        attention_mask = tokens["attention_mask"].long()
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "attentions": {1: "batch", 3: "seq", 4: "seq"},
        }
        tmp = destino + ".tmp"
        torch.onnx.export(
            wrapper,
            (input_ids, attention_mask),
            tmp,
            input_names=["input_ids", "attention_mask"],
            output_names=["attentions"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(tmp))
        os.replace(tmp, destino)
        del modelo, wrapper
        gc.collect()

    def _quantizar_onnx(self, origem, destino):
        from onnxruntime.quantization import quantize_dynamic, QuantType

        os.makedirs(os.path.dirname(destino), exist_ok=True)
        quantize_dynamic(origem, destino, weight_type=QuantType.QInt8)

    def _preparar_onnx(self):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "Backend ONNX requer onnxruntime. Instale: pip install onnxruntime onnx"
            ) from e

        alvo = self._caminho_onnx(quantized=self.quantize)
        if not os.path.exists(alvo):
            fp32 = self._caminho_onnx(quantized=False)
            if self.quantize and os.path.exists(fp32):
                self._quantizar_onnx(fp32, alvo)
            else:
                if not os.path.exists(fp32):
                    self._exportar_fp32_onnx(fp32)
                if self.quantize:
                    self._quantizar_onnx(fp32, alvo)

        sess_options = ort.SessionOptions()
        # Arena desligada: evita reter GBs de memoria apos lotes grandes.
        sess_options.enable_cpu_mem_arena = False
        self._onnx_session = ort.InferenceSession(
            alvo,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        nomes = {i.name for i in self._onnx_session.get_inputs()}
        if not {"input_ids", "attention_mask"}.issubset(nomes):
            raise RuntimeError(f"Modelo ONNX inesperado: entradas {sorted(nomes)}")

    def _inferir_onnx(self, input_ids, attention_mask):
        out = self._onnx_session.run(
            None,
            {
                "input_ids": np.ascontiguousarray(input_ids, dtype=np.int64),
                "attention_mask": np.ascontiguousarray(attention_mask, dtype=np.int64),
            },
        )[0]
        # Saida ONNX: [layers, batch, heads, seq, seq]
        return torch.from_numpy(np.ascontiguousarray(out))

    @staticmethod
    def _converter_offsets_para_bytes(codigo_texto, offsets):
        """Converte offsets (inicio,fim) de caracteres para bytes.

        Idempotente: se os offsets ja estiverem em bytes, retorna-os sem alteracao.
        Lida com cache antigo que armazenou offsets em caracteres (L3).
        """
        if not offsets:
            return offsets
        n_chars = len(codigo_texto)
        n_bytes = len(codigo_texto.encode("utf-8"))
        # Tabela: pos[i] = byte offset do i-esimo caractere
        pos = [0]
        for ch in codigo_texto:
            pos.append(pos[-1] + len(ch.encode("utf-8")))
        resultado = []
        for item in offsets:
            try:
                s, e = item[0], item[1]
            except Exception:
                resultado.append(item)
                continue
            # Se ha multibyte e o fim ultrapassa o numero de chars, ja esta em bytes
            if n_bytes != n_chars and e > n_chars:
                resultado.append((s, e))
                continue
            # Caso contrario (chars, ou ASCII puro onde bytes==chars): converter
            if 0 <= s < len(pos) and 0 <= e < len(pos):
                resultado.append((pos[s], pos[e]))
            else:
                resultado.append((s, e))
        return resultado

    # ------------------------------------------------------------------
    def executar_pipeline(self, codigo_texto, arquivo_alvo="codigo.py", pooling_method="mean", f_rigor=1.5, language=None):
        if language is not None and language != self.language:
            self.language = language
            self.ast_mapper = ASTMapping(language=language)

        # Tokenizacao unica reutilizada para offsets, modelo e lista de tokens
        if self.backend == "onnx":
            enc = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="np", truncation=True, max_length=self.max_seq_len)
            offsets = self._converter_offsets_para_bytes(codigo_texto, enc["offset_mapping"].tolist()[0])
        else:
            enc = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt", truncation=True, max_length=self.max_seq_len)
            offsets = self._converter_offsets_para_bytes(codigo_texto, enc["offset_mapping"].tolist()[0])

        tree = self.ast_mapper.parse_codigo(codigo_texto)

        attentions, cached_offsets = self.cache.obter(
            codigo_texto, language=self.language, quantized=self.quantize,
            model_id=self.model_name, backend=self.backend,
        )

        if attentions is None:
            if self.backend == "onnx":
                stacked = self._inferir_onnx(enc["input_ids"], enc["attention_mask"])
                attentions = stacked[:, 0].detach().cpu().contiguous()
            else:
                inputs_modelo = {k: v for k, v in enc.items() if k != "offset_mapping"}
                inputs_modelo = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in inputs_modelo.items()}
                with torch.no_grad():
                    outputs = self.model(**inputs_modelo, output_attentions=True)

                attentions = torch.stack([camada.squeeze(0) for camada in outputs.attentions]).detach().cpu()
            self.cache.salvar(
                codigo_texto, attentions, offsets, language=self.language, quantized=self.quantize,
                model_id=self.model_name, backend=self.backend,
            )
            offsets_uso = offsets
        else:
            offsets_uso = self._converter_offsets_para_bytes(
                codigo_texto, cached_offsets if cached_offsets is not None else offsets
            )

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
        # Garante offsets em bytes (L3), inclusive em cache hit
        offsets = self._converter_offsets_para_bytes(codigo_texto, offsets)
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
                    pesos_c = [
                        c_matriz[s, d].item()
                        for s in indices_src
                        for d in indices_dst
                        if s < c_matriz.shape[0] and d < c_matriz.shape[1]
                    ]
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

        offsets_tok = self._converter_offsets_para_bytes(codigo_texto, enc["offset_mapping"].tolist()[0])
        ids_tok = enc["input_ids"]
        if hasattr(ids_tok, "detach"):
            ids_tok = ids_tok.detach().cpu().tolist()
        else:
            ids_tok = np.asarray(ids_tok).tolist()
        tokens_nomes = self.tokenizer.convert_ids_to_tokens(ids_tok[0])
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
            att, off = self.cache.obter(
                it["codigo"], language=self.language, quantized=self.quantize,
                model_id=self.model_name, backend=self.backend,
            )
            if att is not None:
                cached[i] = (att, off)
            else:
                missing.append(i)

        if missing:
            codigos_missing = [itens[i]["codigo"] for i in missing]
            if self.backend == "onnx":
                try:
                    micro = int(os.environ.get("SADA_ONNX_BATCH_SIZE", "4") or 0)
                except ValueError:
                    micro = 4
                tamanho = micro if micro > 0 else len(codigos_missing)
                for inicio in range(0, len(codigos_missing), tamanho):
                    fim = inicio + tamanho
                    bloco = missing[inicio:fim]
                    enc = self.tokenizer(
                        [itens[i]["codigo"] for i in bloco],
                        return_offsets_mapping=True,
                        padding=True,
                        truncation=True,
                        max_length=self.max_seq_len,
                        return_tensors="np",
                    )
                    stacked = self._inferir_onnx(enc["input_ids"], enc["attention_mask"])
                    for j, i in enumerate(bloco):
                        mask = enc["attention_mask"][j]
                        seq_len = int(mask.sum().item())
                        off_j = enc["offset_mapping"][j][:seq_len]
                        if hasattr(off_j, "detach"):
                            off_j = off_j.detach().cpu()
                        offsets_i = self._converter_offsets_para_bytes(itens[i]["codigo"], off_j.tolist())
                        att_i = stacked[:, j, :, :seq_len, :seq_len].detach().cpu().contiguous()
                        self.cache.salvar(
                            itens[i]["codigo"], att_i, offsets_i, language=self.language,
                            quantized=self.quantize, model_id=self.model_name, backend=self.backend,
                        )
                        cached[i] = (att_i, offsets_i)
                        del att_i
                    del stacked, enc
            else:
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
                    off_j = enc["offset_mapping"][j][:seq_len]
                    if hasattr(off_j, "detach"):
                        off_j = off_j.detach().cpu()
                    offsets_i = self._converter_offsets_para_bytes(itens[i]["codigo"], off_j.tolist())
                    att_i = stacked[:, j, :, :seq_len, :seq_len].detach().cpu().contiguous()
                    self.cache.salvar(
                        itens[i]["codigo"], att_i, offsets_i, language=self.language,
                        quantized=self.quantize, model_id=self.model_name, backend=self.backend,
                    )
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
