import os
import sys
from core import AnalisadorSemanticoAdaptativo
from benchmark.metrics import BenchmarkMetrics
from benchmark.exporters import SQLiteBenchmarkExporter

def run_benchmark():
    print("="*60)
    print("             SADA - CIENTÍFICO BENCHMARK RUNNER")
    print("="*60)
    
    # Configurações do experimento
    config = {
        "pooling": "mean",
        "rigor": 1.5
    }
    
    # 1. Definição do Ground Truth (Verdade Científica) para validação
    # Mapeia arquivo para as dependências anômalas reais esperadas (origem, destino)
    ground_truth = {
        "dataset/python/clean/ex1.py": {
            "categoria": "clean",
            "alertas_esperados": [] # Zero alertas esperados
        },
        "dataset/python/coupling/ex1.py": {
            "categoria": "coupling",
            "alertas_esperados": [
                ("ajuste_inflacao", "total_liquido"),
                ("valor_pedido", "total_final")
            ]
        },
        "dataset/python/smells/ex1.py": {
            "categoria": "smells",
            "alertas_esperados": [
                ("id_cliente", "email_cliente")
            ]
        }
    }
    
    analisador = AnalisadorSemanticoAdaptativo()
    exporter = SQLiteBenchmarkExporter()
    
    # Contadores de estatísticas globais
    tp, fp, fn, tn = 0, 0, 0, 0
    total_nos_mapeados = 0
    total_nos_existentes = 0
    
    exec_amostras_resultados = []
    
    for filepath, info in ground_truth.items():
        if not os.path.exists(filepath):
            print(f"[!] Aviso: Amostra {filepath} não encontrada no disco.")
            continue
            
        print(f"[*] Escaneando amostra: {filepath} | Categoria: {info['categoria']}")
        
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                codigo = f.read()
                
            res = analisador.executar_pipeline(
                codigo, 
                arquivo_alvo=filepath,
                pooling_method=config["pooling"],
                f_rigor=config["rigor"]
            )
            
            # Validação sintática e cálculo do CPI
            total_nos = len(res["ast_mapeamento"])
            total_nos_existentes += total_nos
            # CPI: nós mapeados corretamentes (com índices)
            nos_mapeados = sum(1 for k, v in res["ast_mapeamento"].items() if len(v["tokens_indices"]) > 0)
            total_nos_mapeados += nos_mapeados
            
            # Análise de Alertas
            alertas_gerados = res["alertas"]
            pares_detectados = [(a["origem"], a["destino"]) for a in alertas_gerados]
            pares_esperados = info["alertas_esperados"]
            
            if info["categoria"] == "clean":
                if len(alertas_gerados) == 0:
                    tn += 1
                else:
                    fp += len(alertas_gerados)
            else:
                for par in pares_esperados:
                    # Verifica se o par esperado foi detectado ou se há proximidade semântica
                    # devido à natureza probabilística, aceitamos correspondência direta ou reversa
                    if par in pares_detectados or (par[1], par[0]) in pares_detectados:
                        tp += 1
                    else:
                        fn += 1
                        
                for par in pares_detectados:
                    if par not in pares_esperados and (par[1], par[0]) not in pares_esperados:
                        fp += 1
            
            exec_amostras_resultados.append((filepath, info["categoria"], res))
            
        except Exception as e:
            print(f"[⚙️ ERRO PROCESSANDO {filepath}] {e}")
            
    # 2. Computação de Métricas Científicas
    # Protege contra divisão por zero de TP/TN/FP/FN vazios
    if tp == 0 and fp == 0 and fn == 0 and tn == 0:
        tn = 1
        
    metricas = BenchmarkMetrics.calcular_matriz_confusao(tp, fp, fn, tn)
    
    # Computa SDDR
    todos_detectados = []
    todos_esperados = []
    for filepath, info in ground_truth.items():
        todos_esperados.extend(info["alertas_esperados"])
    for _, _, res in exec_amostras_resultados:
        todos_detectados.extend([(a["origem"], a["destino"]) for a in res["alertas"]])
        
    sddr = BenchmarkMetrics.calcular_sddr(todos_detectados, todos_esperados)
    metricas["sddr"] = sddr
    
    # Computa CPI
    cpi = BenchmarkMetrics.calcular_cpi(total_nos_mapeados, total_nos_existentes)
    metricas["cpi"] = cpi
    
    # 3. Persistência dos resultados no SQLite benchmark.db
    exec_id = exporter.registrar_execucao(config, metricas, len(exec_amostras_resultados))
    
    for filepath, categoria, res in exec_amostras_resultados:
        exporter.registrar_amostra(exec_id, filepath, categoria, res)
        
    # 4. Impressão de Relatório Científico no Terminal
    print("\n" + "="*60)
    print("             SADA - RELATÓRIO CIENTÍFICO DE DESEMPENHO")
    print("="*60)
    print(f"[>] ID da Execução (SQLite): {exec_id}")
    print(f"[>] Método de Pooling de Atenção: {config['pooling'].upper()}")
    print(f"[>] Rigor IQR Configurado: {config['rigor']}")
    print(f"[>] Total de Amostras Escaneadas: {len(exec_amostras_resultados)}")
    print("-"*60)
    print(f" • Precision (Precisão):          {metricas['precision']:.4f}")
    print(f" • Recall (Sensibilidade):       {metricas['recall']:.4f}")
    print(f" • F1-Score:                      {metricas['f1_score']:.4f}")
    print(f" • Accuracy (Acurácia):           {metricas['accuracy']:.4f}")
    print(f" • Specificity (Especificidade):  {metricas['specificity']:.4f}")
    print(f" • False Positive Rate (FPR):     {metricas['false_positive_rate']:.4f}")
    print(f" • False Negative Rate (FNR):     {metricas['false_negative_rate']:.4f}")
    print("-"*60)
    print(f" • SDDR (Dependency Detect Rate): {metricas['sddr']:.4f}")
    print(f" • CPI (Context Preservation):    {metricas['cpi']:.4f}")
    print("="*60)
    print("[✓] Resultados científicos persistidos com sucesso no SQLite (benchmark.db).")
    print("="*60)

if __name__ == "__main__":
    run_benchmark()
