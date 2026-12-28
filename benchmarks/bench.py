import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psutil
from core import AnalisadorSemanticoAdaptativo
from core.ast_mapping import ASTMapping

CORPUS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")
EXTENSOES = (".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go")


def listar_arquivos():
    arquivos = []
    for f in sorted(os.listdir(CORPUS_DIR)):
        if f.lower().endswith(EXTENSOES):
            arquivos.append(os.path.join(CORPUS_DIR, f))
    return arquivos


def byte_offset_para_linha(codigo, off):
    try:
        texto = codigo.encode("utf-8")[:off].decode("utf-8", errors="replace")
    except Exception:
        return 1
    return texto.count("\n") + 1


def snapshot_qualidade(resultados, codigos):
    alertas = []
    total = 0
    for res in resultados:
        arq = res.get("arquivo_alvo", "")
        codigo = codigos.get(arq, "")
        ast_map = res.get("ast_mapeamento", {}) or {}
        for a in res.get("alertas", []):
            info = ast_map.get(a.get("origem")) if isinstance(ast_map, dict) else None
            linha = 1
            if isinstance(info, dict) and "start_byte" in info:
                linha = byte_offset_para_linha(codigo, info["start_byte"])
            alertas.append({
                "arquivo": os.path.basename(arq),
                "linha": linha,
                "identificador": a.get("origem"),
                "score": a.get("peso_atencao"),
            })
            total += 1
    return {"total_alertas": total, "alertas": alertas}


def medir_memoria():
    try:
        return psutil.Process().memory_info().rss
    except Exception:
        return 0


def rodar_benchmark(quantize=False, device=None, backend=None):
    arquivos = listar_arquivos()
    codigos = {}
    for p in arquivos:
        with open(p, encoding="utf-8") as f:
            codigos[p] = f.read()

    # Artefato ONNX persistente entre execucoes do benchmark
    onnx_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".cache", "onnx") if backend == "onnx" else None

    # Cold start
    t0 = time.perf_counter()
    cache_dir = tempfile.mkdtemp()
    analisador = AnalisadorSemanticoAdaptativo(
        cache_dir=cache_dir, use_gpu=False, device=device, quantize=quantize,
        backend=backend, onnx_dir=onnx_dir,
    )
    t_load = time.perf_counter() - t0

    # Unitario (sem cache)
    t0 = time.perf_counter()
    resultados_unit = []
    for p in arquivos:
        from core.ast_mapping import ASTMapping
        lang = ASTMapping.detectar_por_extensao(p)
        res = analisador.executar_pipeline(
            codigos[p], arquivo_alvo=p, language=lang
        )
        resultados_unit.append(res)
    t_unit = time.perf_counter() - t0

    # Lote (sem cache) - novo cache dir para evitar hits
    cache_dir2 = tempfile.mkdtemp()
    analisador2 = AnalisadorSemanticoAdaptativo(
        cache_dir=cache_dir2, use_gpu=False, device=device, quantize=quantize,
        backend=backend, onnx_dir=onnx_dir,
    )
    itens = [{"codigo": codigos[p], "arquivo_alvo": p} for p in arquivos]
    t0 = time.perf_counter()
    resultados_batch = analisador2.executar_lote(itens)
    t_batch = time.perf_counter() - t0

    # Cache hit (segunda passagem no analisador original)
    t0 = time.perf_counter()
    for p in arquivos:
        from core.ast_mapping import ASTMapping
        lang = ASTMapping.detectar_por_extensao(p)
        analisador.executar_pipeline(codigos[p], arquivo_alvo=p, language=lang)
    t_cache = time.perf_counter() - t0

    mem_pico = medir_memoria()

    snap = snapshot_qualidade(resultados_unit, codigos)

    n = len(arquivos)
    return {
        "backend": analisador.backend,
        "quantize": quantize,
        "device": str(analisador.device),
        "num_arquivos": n,
        "t_load_s": round(t_load, 4),
        "t_unit_total_s": round(t_unit, 4),
        "ms_por_arquivo_unit": round(t_unit / n * 1000, 2) if n else 0,
        "t_batch_total_s": round(t_batch, 4),
        "ms_por_arquivo_batch": round(t_batch / n * 1000, 2) if n else 0,
        "t_cache_total_s": round(t_cache, 4),
        "mem_rss_bytes": mem_pico,
        "qualidade": snap,
    }


def comparar(base, atual):
    print("=== Comparacao ===")
    for k in ("t_load_s", "t_unit_total_s", "ms_por_arquivo_unit",
              "t_batch_total_s", "ms_por_arquivo_batch", "t_cache_total_s",
              "mem_rss_bytes"):
        b = base.get(k)
        a = atual.get(k)
        delta = a - b if (isinstance(a, (int, float)) and isinstance(b, (int, float))) else None
        print(f"{k}: base={b} atual={a} delta={delta}")
    # alertas
    ba = base.get("qualidade", {}).get("total_alertas", 0)
    aa = atual.get("qualidade", {}).get("total_alertas", 0)
    print(f"total_alertas: base={ba} atual={aa} delta={aa - ba}")
    base_ids = {(a["arquivo"], a["identificador"], a["linha"]) for a in base.get("qualidade", {}).get("alertas", [])}
    atual_ids = {(a["arquivo"], a["identificador"], a["linha"]) for a in atual.get("qualidade", {}).get("alertas", [])}
    print("alertas perdidos:", base_ids - atual_ids)
    print("alertas novos:", atual_ids - base_ids)


def main():
    parser = argparse.ArgumentParser(description="SADA Benchmark")
    parser.add_argument("--save", help="Caminho para salvar JSON de resultados")
    parser.add_argument("--compare", help="Caminho do JSON base para comparar")
    parser.add_argument("--quantize", action="store_true", help="Ativa quantizacao INT8 (PyTorch CPU ou ONNX QInt8)")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default=None, help="Backend de inferencia (default: env SADA_BACKEND ou pytorch)")
    parser.add_argument("--device", default=None, help="Dispositivo (cpu/cuda)")
    args = parser.parse_args()

    _backend = args.backend or os.environ.get("SADA_BACKEND", "pytorch")
    resultado = rodar_benchmark(quantize=args.quantize, device=args.device, backend=_backend)
    print(json.dumps(resultado, indent=2))

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(resultado, f, indent=2)
        print(f"[✓] Salvo em {args.save}")

    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            base = json.load(f)
        comparar(base, resultado)


if __name__ == "__main__":
    main()