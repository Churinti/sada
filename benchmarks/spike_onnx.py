"""
Spike ONNX (Fase 4 — PoC isolado)

Objetivo: validar o export do CodeBERT com attentions para ONNX Runtime,
paridade numerica FP32 (batch=1 e batch=2 com padding), quantizacao INT8
dinamica, latencia (ms/arquivo), RSS e drift de alertas contra
benchmarks/baseline_fp32.json.

NAO altera core/analyzer.py nem core/caching.py.

Uso:
    python benchmarks/spike_onnx.py            # export + paridade + quantize + benchmark
    python benchmarks/spike_onnx.py --bench <onnx> --qual-out <json>   # interno
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = os.environ.get("SADA_MODEL", "microsoft/codebert-base")
CORPUS_DIR = os.path.join(ROOT, "benchmarks", "corpus")
ONNX_DIR = os.path.join(ROOT, ".cache", "onnx")
BASELINE_PATH = os.path.join(ROOT, "benchmarks", "baseline_fp32.json")

# Mesmas extensoes do benchmarks/bench.py (para comparar com o baseline)
EXTENSOES = (".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go")
MAX_LEN = 512


def listar_arquivos():
    arquivos = []
    for f in sorted(os.listdir(CORPUS_DIR)):
        if f.lower().endswith(EXTENSOES):
            arquivos.append(os.path.join(CORPUS_DIR, f))
    return arquivos


def medir_rss():
    import psutil
    try:
        return psutil.Process().memory_info().rss
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Wrapper + export
# ---------------------------------------------------------------------------
def build_wrapper(model):
    import torch
    import torch.nn as nn

    class AttnWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.model = m

        def forward(self, input_ids, attention_mask):
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True,
            )
            # [num_layers, batch, heads, seq, seq]
            return torch.stack(out.attentions, dim=0)

    return AttnWrapper(model)


def export_onnx(model, tokenizer, out_path):
    import torch
    import onnx

    wrapper = build_wrapper(model)
    wrapper.eval()

    tokens = tokenizer(
        "def f(x): return x + 1",
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    )
    input_ids = tokens["input_ids"].long()
    attention_mask = tokens["attention_mask"].long()

    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "attentions": {1: "batch", 3: "seq", 4: "seq"},
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # Caminho classico (dynamo=False) para evitar problemas com mascaras do RoBERTa.
    torch.onnx.export(
        wrapper,
        (input_ids, attention_mask),
        out_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["attentions"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    m = onnx.load(out_path)
    onnx.checker.check_model(m)
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    return {
        "path": out_path,
        "size_mb": round(size_mb, 2),
        "inputs": [i.name for i in m.graph.input],
        "outputs": [o.name for o in m.graph.output],
    }


# ---------------------------------------------------------------------------
# Paridade numerica
# ---------------------------------------------------------------------------
def run_parity(model, tokenizer, onnx_path):
    import torch
    import onnxruntime as ort

    wrapper = build_wrapper(model)
    wrapper.eval()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    arquivos = listar_arquivos()[:2]

    def tokenize_batch(paths, pad):
        textos = []
        for p in paths:
            with open(p, encoding="utf-8") as f:
                textos.append(f.read())
        return tokenizer(
            textos,
            return_tensors="pt",
            padding=pad,
            truncation=True,
            max_length=MAX_LEN,
        )

    resultados = {}

    # batch=1, sem padding
    enc1 = tokenize_batch(arquivos[:1], pad=False)
    ids1 = enc1["input_ids"].long()
    mask1 = enc1["attention_mask"].long()
    with torch.no_grad():
        ref1 = wrapper(ids1, mask1).numpy()
    got1 = sess.run(
        None,
        {"input_ids": ids1.numpy(), "attention_mask": mask1.numpy()},
    )[0]
    resultados["batch1"] = {
        "shape_torch": list(ref1.shape),
        "shape_onnx": list(got1.shape),
        "max_abs_diff": float(np.max(np.abs(ref1 - got1))),
        "mean_abs_diff": float(np.mean(np.abs(ref1 - got1))),
    }

    # batch=2, com padding (tamanhos diferentes)
    enc2 = tokenize_batch(arquivos[:2], pad=True)
    ids2 = enc2["input_ids"].long()
    mask2 = enc2["attention_mask"].long()
    with torch.no_grad():
        ref2 = wrapper(ids2, mask2).numpy()
    got2 = sess.run(
        None,
        {"input_ids": ids2.numpy(), "attention_mask": mask2.numpy()},
    )[0]
    resultados["batch2_padding"] = {
        "shape_torch": list(ref2.shape),
        "shape_onnx": list(got2.shape),
        "max_abs_diff": float(np.max(np.abs(ref2 - got2))),
        "mean_abs_diff": float(np.mean(np.abs(ref2 - got2))),
        "seq_lens": [int(x) for x in mask2.sum(dim=1).tolist()],
    }

    return resultados


# ---------------------------------------------------------------------------
# Quantizacao INT8 dinamica
# ---------------------------------------------------------------------------
def quantize_onnx(fp32_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType

    results = {}
    base = os.path.splitext(fp32_path)[0]
    for name, qtype in (("qint8", QuantType.QInt8), ("quint8", QuantType.QUInt8)):
        out = f"{base}_{name}.onnx"
        try:
            quantize_dynamic(fp32_path, out, weight_type=qtype)
            results[name] = {
                "path": out,
                "size_mb": round(os.path.getsize(out) / (1024 * 1024), 2),
                "ok": True,
            }
        except Exception as e:
            results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return results


# ---------------------------------------------------------------------------
# Alertas (mesma logica do analyzer, sem carregar o modelo PyTorch)
# ---------------------------------------------------------------------------
def _byte_para_linha(codigo, off):
    try:
        texto = codigo.encode("utf-8")[:off].decode("utf-8", errors="replace")
    except Exception:
        return 1
    return texto.count("\n") + 1


def gerar_alertas_com_linha(codigo, arquivo, att_np, offsets, language):
    from core.ast_mapping import ASTMapping
    import torch
    from core.attention import AttentionAggregator
    from core.thresholding import ThresholdDetector

    att = torch.from_numpy(np.asarray(att_np))
    ast_mapper = ASTMapping(language=language)
    tree = ast_mapper.parse_codigo(codigo)
    mapa_ast = ast_mapper.gerar_mapeamento(tree.root_node, offsets)

    camadas_finais = att[8:]
    camada_media_finais = camadas_finais.mean(dim=0)
    matriz_semantica = AttentionAggregator.aggregate(camada_media_finais, method="mean")

    identifiers = list(mapa_ast.keys())
    todos_pesos = []
    pesos_conexao_pares = {}
    for src in identifiers:
        for dst in identifiers:
            if src == dst:
                continue
            idx_src = mapa_ast[src]["tokens_indices"]
            idx_dst = mapa_ast[dst]["tokens_indices"]
            pesos_tokens = []
            for s in idx_src:
                for d in idx_dst:
                    if s < matriz_semantica.shape[0] and d < matriz_semantica.shape[1]:
                        pesos_tokens.append(matriz_semantica[s, d].item())
            if pesos_tokens:
                peso = float(np.mean(pesos_tokens))
                todos_pesos.append(peso)
                pesos_conexao_pares[(src, dst)] = peso

    _, limiar = ThresholdDetector.detectar_outliers_iqr(todos_pesos, f_rigor=1.5)
    media_global = float(np.mean(todos_pesos)) if todos_pesos else 0.0

    alertas = []
    for (src, dst), peso in pesos_conexao_pares.items():
        if peso > limiar and peso > media_global:
            info = mapa_ast.get(src, {})
            off = info.get("start_byte") if isinstance(info, dict) else None
            linha = _byte_para_linha(codigo, off) if off is not None else 1
            alertas.append({
                "arquivo": os.path.basename(arquivo),
                "linha": linha,
                "identificador": src,
                "score": peso,
            })
    return alertas


# ---------------------------------------------------------------------------
# Benchmark ONNX em subprocesso limpo (RSS isolado)
# ---------------------------------------------------------------------------
def bench_onnx(onnx_path, qual_out):
    import onnxruntime as ort
    from transformers import AutoTokenizer
    from core.ast_mapping import ASTMapping

    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    t_load = time.perf_counter() - t_start

    arquivos = listar_arquivos()
    infer_ms = []
    total_ms = []
    alertas_snap = []
    rss_peak = 0

    for p in arquivos:
        with open(p, encoding="utf-8") as f:
            codigo = f.read()
        lang = ASTMapping.detectar_por_extensao(p)

        t0 = time.perf_counter()
        enc = tokenizer(
            codigo,
            return_tensors="np",
            truncation=True,
            max_length=MAX_LEN,
        )
        ids = enc["input_ids"].astype(np.int64)
        mask = enc["attention_mask"].astype(np.int64)
        t_tok = time.perf_counter()

        att = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        # att: [layers, batch, heads, seq, seq] -> item unico: [layers, heads, seq, seq]
        att_item = att[:, 0]
        t_infer = time.perf_counter()

        # offsets alinhados ao sequencial sem padding
        enc_off = tokenizer(
            codigo,
            return_offsets_mapping=True,
            truncation=True,
            max_length=MAX_LEN,
        )
        offsets = enc_off["offset_mapping"]
        alertas = gerar_alertas_com_linha(
            codigo, p, att_item, offsets, lang
        )
        t_end = time.perf_counter()

        infer_ms.append((t_infer - t_tok) * 1000)
        total_ms.append((t_end - t0) * 1000)
        alertas_snap.extend(alertas)
        rss_peak = max(rss_peak, medir_rss())

    n = len(arquivos)
    out = {
        "onnx_path": onnx_path,
        "onnx_size_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 2),
        "num_arquivos": n,
        "t_load_s": round(t_load, 4),
        "ms_por_arquivo_infer": round(float(np.mean(infer_ms)), 2),
        "ms_por_arquivo_total": round(float(np.mean(total_ms)), 2),
        "rss_bytes": int(rss_peak),
        "rss_mb": round(rss_peak / (1024 * 1024), 1),
        "qualidade": {"total_alertas": len(alertas_snap), "alertas": alertas_snap},
    }
    with open(qual_out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "qualidade"}))


def bench_torch(qual_out):
    import torch
    from transformers import AutoTokenizer, AutoModel
    from core.ast_mapping import ASTMapping

    t_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
    model.eval()
    t_load = time.perf_counter() - t_start

    arquivos = listar_arquivos()
    infer_ms = []
    total_ms = []
    alertas_snap = []
    rss_peak = 0

    for p in arquivos:
        with open(p, encoding="utf-8") as f:
            codigo = f.read()
        lang = ASTMapping.detectar_por_extensao(p)

        t0 = time.perf_counter()
        enc = tokenizer(
            codigo,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LEN,
        )
        offsets = enc["offset_mapping"].tolist()[0]
        ids = enc["input_ids"].long()
        mask = enc["attention_mask"].long()
        t_tok = time.perf_counter()

        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, output_attentions=True)
        att = torch.stack([c.squeeze(0) for c in out.attentions]).numpy()
        t_infer = time.perf_counter()

        alertas = gerar_alertas_com_linha(codigo, p, att, offsets, lang)
        t_end = time.perf_counter()

        infer_ms.append((t_infer - t_tok) * 1000)
        total_ms.append((t_end - t0) * 1000)
        alertas_snap.extend(alertas)
        rss_peak = max(rss_peak, medir_rss())

    out = {
        "backend": "torch",
        "model": MODEL_NAME,
        "num_arquivos": len(arquivos),
        "t_load_s": round(t_load, 4),
        "ms_por_arquivo_infer": round(float(np.mean(infer_ms)), 2),
        "ms_por_arquivo_total": round(float(np.mean(total_ms)), 2),
        "rss_bytes": int(rss_peak),
        "rss_mb": round(rss_peak / (1024 * 1024), 1),
        "qualidade": {"total_alertas": len(alertas_snap), "alertas": alertas_snap},
    }
    with open(qual_out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "qualidade"}))


def run_bench_child(onnx_path, qual_out):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--bench",
        onnx_path,
        "--qual-out",
        qual_out,
    ]
    env = dict(os.environ)
    env["SADA_MODEL"] = MODEL_NAME
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"bench child falhou: {proc.stderr[-2000:]}")
    with open(qual_out, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Comparacao de qualidade
# ---------------------------------------------------------------------------
def comparar_qualidade(base, atual):
    base_al = base.get("alertas", [])
    at_al = atual.get("alertas", [])
    key = lambda a: (a["arquivo"], a["linha"], a["identificador"])
    b_ids = {key(a) for a in base_al}
    a_ids = {key(a) for a in at_al}
    base_scores = {}
    for a in base_al:
        base_scores.setdefault(key(a), []).append(a.get("score", 0.0))
    at_scores = {}
    for a in at_al:
        at_scores.setdefault(key(a), []).append(a.get("score", 0.0))

    # diff de score nos alertas comuns (ordenando scores)
    max_score_diff = 0.0
    comuns = b_ids & a_ids
    for k in comuns:
        bs = sorted(base_scores.get(k, []))
        as_ = sorted(at_scores.get(k, []))
        for x, y in zip(bs, as_):
            max_score_diff = max(max_score_diff, abs(float(x) - float(y)))

    return {
        "base_total": len(base_al),
        "atual_total": len(at_al),
        "delta_total": len(at_al) - len(base_al),
        "alertas_perdidos": len(b_ids - a_ids),
        "alertas_novos": len(a_ids - b_ids),
        "max_score_diff": max_score_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="SADA spike ONNX")
    parser.add_argument("--bench", help="(interno) roda benchmark de um .onnx")
    parser.add_argument("--torch-bench", action="store_true", help="(interno) roda benchmark PyTorch")
    parser.add_argument("--qual-out", help="(interno) salva qualidade em JSON")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    global MODEL_NAME
    if args.model:
        MODEL_NAME = args.model

    if args.bench:
        bench_onnx(args.bench, args.qual_out)
        return

    if args.torch_bench:
        bench_torch(args.qual_out)
        return

    if args.bench_only:
        fp32_path = os.path.join(ONNX_DIR, "codebert_attn_fp32.onnx")
        with open(BASELINE_PATH, encoding="utf-8") as f:
            baseline = json.load(f)
        resultado = {
            "model": MODEL_NAME,
            "baseline": {
                "ms_por_arquivo_batch": baseline.get("ms_por_arquivo_batch"),
                "ms_por_arquivo_unit": baseline.get("ms_por_arquivo_unit"),
                "mem_rss_bytes": baseline.get("mem_rss_bytes"),
                "total_alertas": baseline.get("qualidade", {}).get("total_alertas"),
            },
        }
        variantes = [("fp32", fp32_path)]
        for name in ("qint8", "quint8"):
            p = os.path.join(ONNX_DIR, f"codebert_attn_fp32_{name}.onnx")
            if os.path.exists(p):
                variantes.append((name, p))
        for name, p in variantes:
            qual = os.path.join(ONNX_DIR, f"qual_{name}.json")
            b = run_bench_child(p, qual)
            resultado[f"bench_{name}"] = {k: v for k, v in b.items() if k != "qualidade"}
            resultado[f"drift_{name}"] = comparar_qualidade(
                baseline.get("qualidade", {}), b.get("qualidade", {})
            )
        out_path = os.path.join(ONNX_DIR, "spike_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(resultado, f, ensure_ascii=False, indent=2)
        print("\n=== RESULTADO FINAL (bench-only) ===")
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
        print(f"\nSalvo em {out_path}")
        return

    import torch
    from transformers import AutoTokenizer, AutoModel

    os.makedirs(ONNX_DIR, exist_ok=True)
    fp32_path = os.path.join(ONNX_DIR, "codebert_attn_fp32.onnx")

    resultado = {"model": MODEL_NAME, "onnx_dir": ONNX_DIR}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
    model.eval()

    if not args.skip_export or not os.path.exists(fp32_path):
        print("[1/5] Exportando ONNX (FP32, dynamo=False, opset=17)...")
        exp = export_onnx(model, tokenizer, fp32_path)
        resultado["export"] = exp
        print("      export:", json.dumps(exp))
    else:
        resultado["export"] = {
            "path": fp32_path,
            "size_mb": round(os.path.getsize(fp32_path) / (1024 * 1024), 2),
        }

    if not args.skip_bench:
        print("[2/5] Paridade numerica FP32 (batch=1 e batch=2 com padding)...")
        resultado["parity"] = run_parity(model, tokenizer, fp32_path)
        print("      parity:", json.dumps(resultado["parity"]))

    # Libera modelo PyTorch antes de quantizar/medir
    del model
    gc.collect()

    if not args.skip_bench:
        print("[3/5] Quantizando INT8 dinamico (QInt8 e QUInt8)...")
        q = quantize_onnx(fp32_path)
        resultado["quantization"] = q
        print("      quant:", json.dumps(q))

    if not args.skip_bench:
        print("[4/5] Benchmark ONNX FP32 em subprocesso limpo...")
        qual_fp32 = os.path.join(ONNX_DIR, "qual_fp32.json")
        b_fp32 = run_bench_child(fp32_path, qual_fp32)
        resultado["bench_fp32"] = {k: v for k, v in b_fp32.items() if k != "qualidade"}

        with open(BASELINE_PATH, encoding="utf-8") as f:
            baseline = json.load(f)
        resultado["baseline"] = {
            "ms_por_arquivo_batch": baseline.get("ms_por_arquivo_batch"),
            "ms_por_arquivo_unit": baseline.get("ms_por_arquivo_unit"),
            "mem_rss_bytes": baseline.get("mem_rss_bytes"),
            "total_alertas": baseline.get("qualidade", {}).get("total_alertas"),
        }
        resultado["drift_fp32"] = comparar_qualidade(
            baseline.get("qualidade", {}), b_fp32.get("qualidade", {})
        )

        for qname, qinfo in resultado.get("quantization", {}).items():
            if not qinfo.get("ok"):
                continue
            print(f"[5/5] Benchmark ONNX INT8 ({qname}) em subprocesso limpo...")
            qual = os.path.join(ONNX_DIR, f"qual_{qname}.json")
            b = run_bench_child(qinfo["path"], qual)
            resultado[f"bench_{qname}"] = {
                k: v for k, v in b.items() if k != "qualidade"
            }
            resultado[f"drift_{qname}"] = comparar_qualidade(
                baseline.get("qualidade", {}), b.get("qualidade", {})
            )

    out_path = os.path.join(ONNX_DIR, "spike_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    print("\n=== RESULTADO FINAL ===")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    print(f"\nSalvo em {out_path}")


if __name__ == "__main__":
    main()
