import sqlite3
import os
import json

class SQLiteBenchmarkExporter:
    def __init__(self, db_path="benchmark.db"):
        self.db_path = db_path
        self._inicializar_banco()
        
    def _inicializar_banco(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Tabela 1: Histórico de execuções globais
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS execucoes_benchmark (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                pooling_method TEXT,
                rigor_iqr REAL,
                total_arquivos INTEGER,
                precision REAL,
                recall REAL,
                f1_score REAL,
                accuracy REAL,
                sddr REAL,
                cpi REAL
            )
        """)
        
        # Tabela 2: Relatório detalhado por arquivo/amostra
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analise_amostras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                execucao_id INTEGER,
                arquivo TEXT,
                categoria TEXT,
                threshold_dinamico REAL,
                num_nos INTEGER,
                num_arestas INTEGER,
                densidade REAL,
                num_alertas INTEGER,
                FOREIGN KEY (execucao_id) REFERENCES execucoes_benchmark(id)
            )
        """)
        
        # Tabela 3: Alertas individuais disparados
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alertas_benchmark (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amostra_id INTEGER,
                camada INTEGER,
                origem TEXT,
                destino TEXT,
                peso_atencao REAL,
                mensagem TEXT,
                FOREIGN KEY (amostra_id) REFERENCES analise_amostras(id)
            )
        """)
        
        conn.commit()
        conn.close()
        
    def registrar_execucao(self, config, metricas, total_arquivos):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO execucoes_benchmark (
                pooling_method, rigor_iqr, total_arquivos, precision, recall, f1_score, accuracy, sddr, cpi
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            config.get("pooling", "mean"),
            config.get("rigor", 1.5),
            total_arquivos,
            metricas.get("precision", 0.0),
            metricas.get("recall", 0.0),
            metricas.get("f1_score", 0.0),
            metricas.get("accuracy", 0.0),
            metricas.get("sddr", 0.0),
            metricas.get("cpi", 0.0)
        ))
        
        exec_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return exec_id

    def registrar_amostra(self, exec_id, arquivo, categoria, resultado):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO analise_amostras (
                execucao_id, arquivo, categoria, threshold_dinamico, num_nos, num_arestas, densidade, num_alertas
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            exec_id,
            arquivo,
            categoria,
            resultado.get("threshold_dinamico", 0.0),
            resultado.get("metricas_adicionais", {}).get("num_nos", 0),
            resultado.get("metricas_adicionais", {}).get("num_arestas", 0),
            resultado.get("metricas_adicionais", {}).get("densidade", 0.0),
            len(resultado.get("alertas", []))
        ))
        
        amostra_id = cursor.lastrowid
        
        # Registra alertas individuais da amostra
        for alerta in resultado.get("alertas", []):
            cursor.execute("""
                INSERT INTO alertas_benchmark (
                    amostra_id, camada, origem, destino, peso_atencao, mensagem
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                amostra_id,
                alerta.get("camada", 0),
                alerta.get("origem", ""),
                alerta.get("destino", ""),
                alerta.get("peso_atencao", 0.0),
                alerta.get("mensagem", "")
            ))
            
        conn.commit()
        conn.close()
        return amostra_id
