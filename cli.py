import argparse
import sys
import os
import json
import subprocess
import hashlib
from concurrent.futures import ThreadPoolExecutor
from core import AnalisadorSemanticoAdaptativo

def gerar_relatorio_html(dados_json, output_path):
    """
    Gera um relatório HTML estático espetacular, contendo visualização premium,
    micro-animações e o grafo semântico interativo renderizado via Cytoscape.js (via CDN).
    """
    # Escapa caracteres que poderiam fechar a tag <script> no HTML gerado.
    dados_str = (
        json.dumps(dados_json, indent=2)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    
    html_content = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>SADA - Relatório de Auditoria Semântica</title>
    <!-- Fonte Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
    <!-- Cytoscape.js CDN -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/cytoscape/3.26.0/cytoscape.min.js"></script>
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: rgba(17, 24, 39, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --primary: #4f46e5;
            --primary-glow: rgba(79, 70, 229, 0.4);
            --accent: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
        }}

        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            background-color: var(--bg-color);
            color: var(--text-main);
            font-family: 'Outfit', sans-serif;
            min-height: 100vh;
            padding: 2rem;
            background-image: 
                radial-gradient(at 0% 0%, rgba(79, 70, 229, 0.15) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(16, 185, 129, 0.1) 0px, transparent 50%);
        }}

        header {{
            margin-bottom: 2rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1.5rem;
        }}

        h1 {{
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 50%, #10b981 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }}

        .subtitle {{
            color: var(--text-muted);
            font-size: 1rem;
        }}

        .grid-dashboard {{
            display: grid;
            grid-template-columns: 1fr 2fr;
            gap: 2rem;
        }}

        .panel {{
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        }}

        .panel-title {{
            font-size: 1.25rem;
            font-weight: 600;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            color: #ffffff;
        }}

        .metric-card {{
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
            margin-bottom: 1rem;
        }}

        .metric-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: var(--accent);
            margin-top: 0.25rem;
        }}

        .metric-label {{
            font-size: 0.85rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05rem;
        }}

        #cy {{
            width: 100%;
            height: 500px;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 12px;
            border: 1px solid var(--border-color);
        }}

        .alerta-row {{
            background: rgba(239, 68, 68, 0.1);
            border-left: 4px solid var(--danger);
            padding: 0.75rem;
            border-radius: 4px;
            margin-bottom: 0.5rem;
            font-size: 0.9rem;
        }}

        .alerta-header {{
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 0.25rem;
            display: flex;
            justify-content: space-between;
        }}

        .footer {{
            margin-top: 3rem;
            text-align: center;
            color: var(--text-muted);
            font-size: 0.85rem;
            border-top: 1px solid var(--border-color);
            padding-top: 1.5rem;
        }}
    </style>
</head>
<body>

    <header>
        <h1>SADA // Auditoria Semântica</h1>
        <div class="subtitle">Análise avançada de acoplamento oculto e integridade do fluxo de dados via CodeBERT</div>
    </header>

    <div class="grid-dashboard">
        <div style="display: flex; flex-direction: column; gap: 2rem;">
            <div class="panel">
                <div class="panel-title">Métricas de Execução</div>
                
                <div class="metric-card">
                    <div class="metric-label">Arquivo Analisado</div>
                    <div class="metric-value" style="font-size: 1.25rem; color: #fff; word-break: break-all;">
                        {dados_json["arquivo_alvo"]}
                    </div>
                </div>

                <div class="metric-card">
                    <div class="metric-label">Limiar IQR Dinâmico</div>
                    <div class="metric-value">{dados_json["threshold_dinamico"]:.6f}</div>
                </div>

                <div class="metric-card">
                    <div class="metric-label">Densidade do Grafo</div>
                    <div class="metric-value">{dados_json["metricas_adicionais"]["densidade"]:.4f}</div>
                </div>
            </div>

            <div class="panel" style="flex-grow: 1;">
                <div class="panel-title">Alertas Detectados ({len(dados_json["alertas"])})</div>
                <div style="max-height: 250px; overflow-y: auto;">
                    {"" if dados_json["alertas"] else '<div style="color: var(--text-muted); text-align: center; padding: 2rem;">Nenhuma anomalia semântica encontrada.</div>'}
                    {"".join([f'''
                    <div class="alerta-row">
                        <div class="alerta-header">
                            <span>{alerta["origem"]} ➔ {alerta["destino"]}</span>
                            <span style="color: var(--danger)">Peso: {alerta["peso_atencao"]:.5f}</span>
                        </div>
                        <div style="color: var(--text-muted); font-size: 0.8rem;">Camada Neural: {alerta["camada"]} | {alerta["mensagem"]}</div>
                    </div>
                    ''' for alerta in dados_json["alertas"]])}
                </div>
            </div>
        </div>

        <div class="panel">
            <div class="panel-title">Visualização do Grafo de Atenção Adaptativa</div>
            <div id="cy"></div>
        </div>
    </div>

    <div class="footer">
        Desenvolvido via ecossistema SADA — Semantic Attention Dependency Analyzer &copy; 2026
    </div>

    <script>
        const graphData = {dados_str};
        
        // Converte o schema do SADA em elementos legíveis pelo Cytoscape
        const elements = [];
        
        // Adiciona Nós
        graphData.grafo.nos.forEach(node => {{
            elements.push({{
                data: {{ id: node.id, label: node.id, type: node.tipo }}
            }});
        }});
        
        // Adiciona Arestas
        graphData.grafo.arestas.forEach(edge => {{
            if (edge.peso > graphData.threshold_dinamico) {{
                elements.push({{
                    data: {{
                        source: edge.origem,
                        target: edge.destino,
                        weight: edge.peso,
                        color: edge.alerta ? '#ef4444' : '#4f46e5',
                        width: edge.alerta ? 4 : 1
                    }}
                }});
            }}
        }});

        const cy = cytoscape({{
            container: document.getElementById('cy'),
            elements: elements,
            style: [
                {{
                    selector: 'node',
                    style: {{
                        'background-color': '#4f46e5',
                        'label': 'data(label)',
                        'color': '#ffffff',
                        'font-size': '12px',
                        'font-family': 'Outfit, sans-serif',
                        'text-valign': 'center',
                        'text-halign': 'center',
                        'width': '50px',
                        'height': '50px',
                        'border-width': 2,
                        'border-color': '#10b981'
                    }}
                }},
                {{
                    selector: 'node[type="function"]',
                    style: {{
                        'background-color': '#10b981',
                        'border-color': '#059669'
                    }}
                }},
                {{
                    selector: 'node[type="class"]',
                    style: {{
                        'background-color': '#f59e0b',
                        'border-color': '#d97706'
                    }}
                }},
                {{
                    selector: 'edge',
                    style: {{
                        'width': 'data(width)',
                        'line-color': 'data(color)',
                        'target-arrow-color': 'data(color)',
                        'target-arrow-shape': 'triangle',
                        'curve-style': 'bezier',
                        'opacity': 0.8
                    }}
                }}
            ],
            layout: {{
                name: 'cose',
                animate: true,
                padding: 30
            }}
        }});
    </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

EXTENSOES_SUPORTADAS = (".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".cs", ".cpp", ".cc", ".cxx", ".hpp", ".hh")


def coletar_arquivos_git_diff(base_ref, cwd=None):
    """Retorna lista de arquivos alterados (ACMR) filtrados por extensao suportada."""
    cwd = cwd or os.getcwd()
    try:
        out = subprocess.run(
            ["git", "-c", "safe.directory=*", "diff", "--name-only", "--diff-filter=ACMR", f"{base_ref}...HEAD"],
            cwd=cwd, capture_output=True, text=True, check=False,
        )
        if out.returncode != 0:
            # Tenta sem three-dots (merge-base pode nao existir)
            out = subprocess.run(
                ["git", "-c", "safe.directory=*", "diff", "--name-only", "--diff-filter=ACMR", base_ref, "HEAD"],
                cwd=cwd, capture_output=True, text=True, check=False,
            )
    except FileNotFoundError:
        return []
    if out.returncode != 0:
        return []
    arquivos = []
    for linha in out.stdout.splitlines():
        p = linha.strip()
        if not p:
            continue
        if not p.lower().endswith(EXTENSOES_SUPORTADAS):
            continue
        caminho = os.path.join(cwd, p)
        if os.path.isfile(caminho):
            arquivos.append(caminho)
    return arquivos


def byte_offset_para_linha_coluna(codigo, byte_offset):
    """Converte offset em bytes para (linha 1-based, coluna 1-based)."""
    try:
        texto = codigo.encode("utf-8")[:byte_offset].decode("utf-8", errors="replace")
    except Exception:
        texto = ""
    linhas = texto.split("\n")
    linha = len(linhas)
    coluna = len(linhas[-1]) + 1 if linhas else 1
    if linha < 1:
        linha = 1
    if coluna < 1:
        coluna = 1
    return linha, coluna


def caminho_relativo_posix(caminho, base=None):
    base = base or os.getcwd()
    try:
        rel = os.path.relpath(caminho, base)
    except Exception:
        rel = os.path.basename(caminho)
    return rel.replace(os.sep, "/")


def gerar_sarif(resultados_totais, codigo_por_arquivo, base_dir=None, model_id=None):
    """Gera um dicionario SARIF 2.1.0 a partir dos resultados."""
    results = []
    for res in resultados_totais:
        arq = res.get("arquivo_alvo", "")
        codigo = codigo_por_arquivo.get(arq, "")
        uri = caminho_relativo_posix(arq, base_dir)
        ast_map = res.get("ast_mapeamento", {}) or {}
        for alerta in res.get("alertas", []):
            origem = alerta.get("origem")
            info = ast_map.get(origem) if isinstance(ast_map, dict) else None
            start_line = 1
            start_col = 1
            end_line = 1
            end_col = 1
            if isinstance(info, dict) and "start_byte" in info:
                sb = info["start_byte"]
                eb = info.get("end_byte", sb)
                start_line, start_col = byte_offset_para_linha_coluna(codigo, sb)
                end_line, end_col = byte_offset_para_linha_coluna(codigo, eb)
                if end_col < start_col:
                    end_col = start_col
            results.append({
                "ruleId": "SADA001",
                "level": "warning",
                "message": {"text": alerta.get("mensagem", "Acoplamento semantico excessivo")},
                "locations": [{
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {
                            "startLine": start_line,
                            "startColumn": start_col,
                            "endLine": end_line,
                            "endColumn": end_col,
                        },
                    }
                }],
            })
    sarif = {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "SADA",
                    "version": "1.0",
                    "properties": {"model": model_id} if model_id else {},
                    "rules": [{
                        "id": "SADA001",
                        "name": "SemanticCoupling",
                        "shortDescription": {"text": "Detecção de proximidade semântica excessiva (Possível Acoplamento Oculto)."},
                    }],
                }
            },
            "results": results,
        }],
    }
    return sarif


def main():
    parser = argparse.ArgumentParser(description="SADA CLI - Análise Semântica de Código via Atenção Adaptativa")
    parser.add_argument("alvo", help="Caminho do arquivo ou diretório a ser analisado")
    parser.add_argument("--pooling", choices=["mean", "max", "entropy"], default="mean", help="Método de pooling da atenção (padrão: mean)")
    parser.add_argument("--rigor", type=float, default=1.5, help="Fator de rigor IQR para limiar dinâmico (padrão: 1.5)")
    parser.add_argument("--recursive", action="store_true", help="Faz a varredura recursiva de subdiretórios")
    parser.add_argument("--json", action="store_true", help="Retorna o resultado formatado como JSON no terminal")
    parser.add_argument("--export-html", help="Caminho para exportar o relatório estático em HTML")
    parser.add_argument("--language", help="Força a linguagem de análise (python, java, typescript, javascript, go, rust, csharp, cpp). Se omitido, detecta pela extensão.")
    parser.add_argument("--notify", action="store_true", help="Envia notificacoes (Slack/e-mail) conforme variaveis de ambiente SADA_* configuradas")
    parser.add_argument("--max-alertas", type=int, default=None, help="Gate de qualidade: falha (exit 1) se total de alertas for maior que N. Use 0 para falhar em qualquer alerta.")
    parser.add_argument("--sarif", help="Caminho para exportar relatorio SARIF 2.1.0")
    parser.add_argument("--git-diff", dest="git_diff", help="Base ref para analisar apenas arquivos alterados (ex.: origin/main)")
    parser.add_argument("--quantize", action="store_true", help="Ativa quantizacao INT8 (PyTorch CPU ou ONNX QInt8)")
    parser.add_argument("--backend", choices=["pytorch", "onnx"], default=None, help="Backend de inferencia (default: env SADA_BACKEND ou pytorch). Em onnx, --quantize usa QInt8")
    parser.add_argument("--model", dest="model", default=None, help="Modelo HuggingFace (default: env SADA_MODEL ou microsoft/codebert-base)")
    args = parser.parse_args()

    # Coleta de arquivos a analisar
    arquivos = []
    if args.git_diff:
        base_dir = args.alvo if os.path.isdir(args.alvo) else os.getcwd()
        arquivos = coletar_arquivos_git_diff(args.git_diff, cwd=base_dir)
    elif os.path.isdir(args.alvo):
        if args.recursive:
            for root, _, filenames in os.walk(args.alvo):
                for f in filenames:
                    if f.lower().endswith(EXTENSOES_SUPORTADAS):
                        arquivos.append(os.path.join(root, f))
        else:
            for f in os.listdir(args.alvo):
                if f.lower().endswith(EXTENSOES_SUPORTADAS) and os.path.isfile(os.path.join(args.alvo, f)):
                    arquivos.append(os.path.join(args.alvo, f))
    else:
        if os.path.exists(args.alvo):
            arquivos.append(args.alvo)
        else:
            if not args.json:
                print(f"[ERROR] Caminho especificado não encontrado: {args.alvo}")
            sys.exit(2)

    if not arquivos:
        if not args.json:
            print("[*] Nenhum arquivo suportado identificado para varredura.")
        # Gera SARIF vazio se solicitado
        if args.sarif:
            with open(args.sarif, "w", encoding="utf-8") as f:
                json.dump(gerar_sarif([], {}, os.getcwd(), model_id=args.model), f, indent=2)
        sys.exit(0)

    if not args.json:
        print(f"[*] Inicializando varredura em {len(arquivos)} arquivo(s)...")
    import os as _os
    _q = args.quantize or (_os.environ.get("SADA_QUANTIZE", "").strip() in ("1", "true", "True"))
    _b = args.backend or _os.environ.get("SADA_BACKEND", "pytorch")
    analisador = AnalisadorSemanticoAdaptativo(quantize=_q, model_name=args.model, backend=_b)
    
    resultados_totais = []
    codigo_por_arquivo = {}

    # Fast-path index (caminho -> mtime/size/sha256) para pular hashing de arquivos intocados
    fastpath_dir = os.path.join(os.getcwd(), ".cache")
    os.makedirs(fastpath_dir, exist_ok=True)
    fastpath_path = os.path.join(fastpath_dir, "fastpath.json")
    try:
        with open(fastpath_path, "r", encoding="utf-8") as f:
            fastpath = json.load(f)
    except Exception:
        fastpath = {}

    def preparar(arq_path):
        try:
            st = os.stat(arq_path)
            mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
            size = st.st_size
            fp = fastpath.get(arq_path, {})
            sha = fp.get("sha256") if (fp.get("mtime_ns") == mtime_ns and fp.get("size") == size) else None
            with open(arq_path, "r", encoding="utf-8") as f:
                codigo = f.read()
            if sha is None:
                sha = hashlib.sha256(codigo.encode("utf-8")).hexdigest()
            fastpath[arq_path] = {"mtime_ns": mtime_ns, "size": size, "sha256": sha}
            from core.ast_mapping import ASTMapping
            linguagem = args.language if args.language else ASTMapping.detectar_por_extensao(arq_path)
            return (arq_path, codigo, linguagem, None)
        except Exception as e:
            return (arq_path, None, None, e)

    # Estagio 1 (paralelo, leve): leitura, deteccao de linguagem, hash e consulta ao cache implicita
    with ThreadPoolExecutor(max_workers=4) as ex:
        preparados = list(ex.map(preparar, arquivos))

    try:
        with open(fastpath_path, "w", encoding="utf-8") as f:
            json.dump(fastpath, f)
    except Exception:
        pass

    for arq_path, codigo, linguagem, err in preparados:
        if err is not None or codigo is None:
            if not args.json:
                print(f"[⚙️ ERRO EM {arq_path}] {err}")
            continue
        codigo_por_arquivo[arq_path] = codigo

    # Estagio 2 (centralizado): cache misses em uma unica chamada de executar_lote por linguagem
    by_lang = {}
    for arq_path, codigo, linguagem, err in preparados:
        if codigo is None:
            continue
        by_lang.setdefault(linguagem, []).append((arq_path, codigo))

    result_map = {}
    for linguagem, items in by_lang.items():
        itens = [{"codigo": c, "arquivo_alvo": p} for p, c in items]
        try:
            ress = analisador.executar_lote(
                itens,
                pooling_method=args.pooling,
                f_rigor=args.rigor,
                language=linguagem,
            )
            for (p, c), r in zip(items, ress):
                result_map[p] = r
        except Exception as e:
            for p, c in items:
                if not args.json:
                    print(f"[⚙️ ERRO EM {p}] {e}")

    for arq_path in arquivos:
        if arq_path in result_map:
            resultados_totais.append(result_map[arq_path])

    # Processamento e Saídas
    # Exportacao SARIF (arquivo) - antes de notificacoes e gate
    if args.sarif and resultados_totais:
        sarif = gerar_sarif(resultados_totais, codigo_por_arquivo, os.getcwd(), model_id=analisador.model_name)
        with open(args.sarif, "w", encoding="utf-8") as f:
            json.dump(sarif, f, indent=2)
        if not args.json:
            print(f"[✓] Relatorio SARIF exportado em: {args.sarif}")

    if args.json:
        print(json.dumps(resultados_totais, indent=2))

    # Exportação HTML do primeiro arquivo ou relatório agregado
    if args.export_html and resultados_totais:
        gerar_relatorio_html(resultados_totais[0], args.export_html)
        if not args.json:
            print(f"[✓] Relatório HTML premium exportado com sucesso em: {args.export_html}")
        
    alertas_gerais = sum(len(r.get("alertas", [])) for r in resultados_totais)

    if not args.json:
        print("\n" + "="*60)
        print("             VARREDURA DE MÉTRICAS SEMÂNTICAS SADA")
        print("="*60)
        for res in resultados_totais:
            print(f"\n[>] Arquivo: {res['arquivo_alvo']}")
            print(f"    Limiar Dinâmico IQR Calculado: {res['threshold_dinamico']:.6f}")
            print(f"    Estatísticas de Rede: Nós: {res['metricas_adicionais']['num_nos']} | Arestas: {res['metricas_adicionais']['num_arestas']}")
            if res["alertas"]:
                print(f"    [🚨] {len(res['alertas'])} ACAPLAMENTOS ANÔMALOS DETECTADOS:")
                for alerta in res["alertas"]:
                    print(f"      • Camada {alerta['camada']} | {alerta['origem']} ➔ {alerta['destino']} (Peso: {alerta['peso_atencao']:.6f})")
            else:
                print("    [✓] Código limpo. Nenhuma anomalia contextual detectada.")
        print("\n" + "="*60)
        print(f"Fim da auditoria. Total de alertas disparados: {alertas_gerais}")
        print("="*60)
            
    if args.notify and resultados_totais:
        try:
            from core import notifications
            for res in resultados_totais:
                notifications.notificar(res)
            if not args.json:
                print("[✓] Notificacoes enviadas (conforme configuracao de ambiente).")
        except Exception as e:
            if not args.json:
                print(f"[⚙️ ERRO NOTIFICACAO] {e}")

    # Gate de qualidade
    if args.max_alertas is not None:
        if alertas_gerais > args.max_alertas:
            if not args.json:
                print(f"[GATE] FALHOU: {alertas_gerais} alertas > limite {args.max_alertas}")
            sys.exit(1)
        else:
            if not args.json:
                print(f"[GATE] OK: {alertas_gerais} alertas <= limite {args.max_alertas}")

if __name__ == "__main__":
    main()
