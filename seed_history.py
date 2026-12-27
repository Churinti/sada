"""
seed_history.py — Popula o histórico SADA com análises de exemplo.
Envia 6 snippets Python representativos via API para gerar dados reais no SQLite.
"""

import urllib.request
import urllib.error
import json
import time

BASE_URL = "http://127.0.0.1:8080"

# ---------------------------------------------------------------------------
# 6 Exemplos de código Python com diferentes perfis semânticos
# ---------------------------------------------------------------------------
EXEMPLOS = [
    {
        "arquivo_nome": "pipeline_nlp.py",
        "pooling": "entropy",
        "codigo": '''
def tokenizar_texto(texto):
    tokens = texto.lower().split()
    return [t.strip(".,!?") for t in tokens if len(t) > 2]

def calcular_frequencia(tokens):
    freq = {}
    for token in tokens:
        freq[token] = freq.get(token, 0) + 1
    return freq

def normalizar_frequencia(freq):
    total = sum(freq.values())
    return {k: v / total for k, v in freq.items()}

def pipeline_bag_of_words(texto):
    tokens = tokenizar_texto(texto)
    freq = calcular_frequencia(tokens)
    return normalizar_frequencia(freq)

def similaridade_cosseno(vec_a, vec_b):
    chaves = set(vec_a) | set(vec_b)
    dot = sum(vec_a.get(k, 0) * vec_b.get(k, 0) for k in chaves)
    mag_a = sum(v**2 for v in vec_a.values()) ** 0.5
    mag_b = sum(v**2 for v in vec_b.values()) ** 0.5
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
''',
    },
    {
        "arquivo_nome": "grafo_dependencias.py",
        "pooling": "mean",
        "codigo": '''
class No:
    def __init__(self, nome, tipo="funcao"):
        self.nome = nome
        self.tipo = tipo
        self.vizinhos = []
        self.peso = 1.0

    def adicionar_vizinho(self, no, peso=1.0):
        self.vizinhos.append((no, peso))

class GrafoDependencias:
    def __init__(self):
        self.nos = {}
        self.arestas = []

    def adicionar_no(self, nome, tipo="funcao"):
        if nome not in self.nos:
            self.nos[nome] = No(nome, tipo)
        return self.nos[nome]

    def adicionar_aresta(self, origem, destino, peso=1.0):
        no_origem = self.adicionar_no(origem)
        no_destino = self.adicionar_no(destino)
        no_origem.adicionar_vizinho(no_destino, peso)
        self.arestas.append((origem, destino, peso))

    def calcular_centralidade(self):
        centralidade = {nome: 0 for nome in self.nos}
        for origem, destino, _ in self.arestas:
            centralidade[destino] += 1
        total = sum(centralidade.values()) or 1
        return {k: v / total for k, v in centralidade.items()}

    def detectar_ciclos(self):
        visitados = set()
        em_stack = set()

        def dfs(nome):
            visitados.add(nome)
            em_stack.add(nome)
            for vizinho, _ in self.nos[nome].vizinhos:
                if vizinho.nome not in visitados:
                    if dfs(vizinho.nome):
                        return True
                elif vizinho.nome in em_stack:
                    return True
            em_stack.discard(nome)
            return False

        return any(dfs(n) for n in self.nos if n not in visitados)
''',
    },
    {
        "arquivo_nome": "classificador_simples.py",
        "pooling": "attention",
        "codigo": '''
def dividir_dados(X, y, proporcao_treino=0.8):
    n = len(X)
    idx_split = int(n * proporcao_treino)
    return X[:idx_split], X[idx_split:], y[:idx_split], y[idx_split:]

def calcular_distancia_euclidiana(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

def knn_predizer(X_treino, y_treino, x_teste, k=3):
    distancias = [
        (calcular_distancia_euclidiana(x_treino, x_teste), label)
        for x_treino, label in zip(X_treino, y_treino)
    ]
    distancias.sort(key=lambda d: d[0])
    k_vizinhos = [label for _, label in distancias[:k]]
    return max(set(k_vizinhos), key=k_vizinhos.count)

def avaliar_modelo(X_treino, y_treino, X_teste, y_teste, k=3):
    predicoes = [knn_predizer(X_treino, y_treino, x, k) for x in X_teste]
    acertos = sum(p == r for p, r in zip(predicoes, y_teste))
    return acertos / len(y_teste)

def matriz_confusao(y_real, y_pred, classes):
    n = len(classes)
    matriz = [[0] * n for _ in range(n)]
    idx = {c: i for i, c in enumerate(classes)}
    for real, pred in zip(y_real, y_pred):
        matriz[idx[real]][idx[pred]] += 1
    return matriz
''',
    },
    {
        "arquivo_nome": "analisador_ast.py",
        "pooling": "entropy",
        "codigo": '''
def extrair_funcoes(arvore):
    funcoes = []
    for no in percorrer_nos(arvore):
        if no.get("tipo") == "FuncDef":
            funcoes.append({
                "nome": no["nome"],
                "linha": no["linha"],
                "args": no.get("args", []),
                "retorna": no.get("retorna", None),
            })
    return funcoes

def percorrer_nos(no, profundidade=0):
    yield no
    for filho in no.get("filhos", []):
        yield from percorrer_nos(filho, profundidade + 1)

def calcular_complexidade_ciclomatica(funcao):
    decisoes = sum(
        1 for no in percorrer_nos(funcao)
        if no.get("tipo") in ("If", "For", "While", "Try", "With")
    )
    return decisoes + 1

def detectar_codigo_morto(funcoes, chamadas):
    nomes_chamados = set(chamadas)
    return [f for f in funcoes if f["nome"] not in nomes_chamados]

def gerar_relatorio_qualidade(arvore):
    funcoes = extrair_funcoes(arvore)
    return {
        "total_funcoes": len(funcoes),
        "complexidade_media": sum(
            calcular_complexidade_ciclomatica(f) for f in funcoes
        ) / max(len(funcoes), 1),
        "funcoes_sem_retorno": [f["nome"] for f in funcoes if not f["retorna"]],
    }
''',
    },
    {
        "arquivo_nome": "embedding_manager.py",
        "pooling": "mean",
        "codigo": '''
def normalizar_vetor(vetor):
    magnitude = sum(x**2 for x in vetor) ** 0.5
    if magnitude == 0:
        return vetor
    return [x / magnitude for x in vetor]

def pooling_media(embeddings):
    if not embeddings:
        return []
    n = len(embeddings[0])
    return [sum(e[i] for e in embeddings) / len(embeddings) for i in range(n)]

def pooling_max(embeddings):
    if not embeddings:
        return []
    n = len(embeddings[0])
    return [max(e[i] for e in embeddings) for i in range(n)]

def calcular_similaridade_batch(query_emb, corpus_embs, top_k=5):
    query_norm = normalizar_vetor(query_emb)
    scores = []
    for idx, emb in enumerate(corpus_embs):
        emb_norm = normalizar_vetor(emb)
        score = sum(a * b for a, b in zip(query_norm, emb_norm))
        scores.append((idx, score))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]

def construir_indice_semantico(documentos, funcao_embed):
    return {
        doc_id: funcao_embed(texto)
        for doc_id, texto in documentos.items()
    }
''',
    },
    {
        "arquivo_nome": "pipeline_transformers.py",
        "pooling": "attention",
        "codigo": '''
def pre_processar_batch(textos, max_len=512):
    processados = []
    for texto in textos:
        tokens = texto.split()[:max_len]
        processados.append(tokens)
    return processados

def padding_batch(batch, pad_token="[PAD]"):
    max_len = max(len(seq) for seq in batch)
    return [seq + [pad_token] * (max_len - len(seq)) for seq in batch]

def calcular_atencao(query, key, value, escala=None):
    if escala is None:
        escala = len(query) ** 0.5
    scores = [sum(q * k for q, k in zip(query, key)) / escala]
    pesos = softmax(scores)
    return [p * v for p, v in zip(pesos, value)]

def softmax(valores):
    max_val = max(valores)
    exp_vals = [2.718 ** (v - max_val) for v in valores]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]

def extrair_representacao(tokens, camada_atencao):
    embeddings = [camada_atencao(t) for t in tokens]
    return pooling_cls(embeddings)

def pooling_cls(embeddings):
    return embeddings[0] if embeddings else []
''',
    },
]


def submeter_analise(exemplo):
    payload = json.dumps({
        "codigo": exemplo["codigo"],
        "pooling": exemplo["pooling"],
        "arquivo_nome": exemplo["arquivo_nome"],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{BASE_URL}/api/analyze",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            resp = json.loads(r.read())
            return resp.get("analysis_id")
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"  [HTTP {e.code}] {body[:200]}")
        return None


def aguardar_conclusao(analysis_id, timeout=180):
    url = f"{BASE_URL}/api/analyze/{analysis_id}"
    inicio = time.time()
    while time.time() - inicio < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                estado = json.loads(r.read())
                status = estado.get("status")
                progress = estado.get("progress", 0)
                step = estado.get("step", "")
                print(f"    [{progress:3d}%] {step}", end="\r", flush=True)
                if status == "completed":
                    print(f"    [100%] concluído!              ")
                    return True
                elif status == "error":
                    print(f"    [ERRO] {estado.get('message', '')}")
                    return False
        except Exception as e:
            print(f"    [poll erro] {e}")
        time.sleep(2)
    print(f"    [TIMEOUT] {analysis_id[:8]}")
    return False


def main():
    print("=" * 60)
    print("  SADA — Seed de Histórico com Exemplos")
    print("=" * 60)

    total_ok = 0
    for i, exemplo in enumerate(EXEMPLOS, 1):
        nome = exemplo["arquivo_nome"]
        pooling = exemplo["pooling"]
        print(f"\n[{i}/{len(EXEMPLOS)}] {nome} (pooling={pooling})")

        analysis_id = submeter_analise(exemplo)
        if not analysis_id:
            print("  ⚠  Não foi possível submeter — pulando.")
            continue

        print(f"  ID: {analysis_id[:8]}...")
        ok = aguardar_conclusao(analysis_id)
        if ok:
            total_ok += 1
            print(f"  ✅ Salvo no histórico.")
        else:
            print(f"  ❌ Análise falhou.")

        # Pequena pausa entre requisições
        if i < len(EXEMPLOS):
            time.sleep(1)

    print("\n" + "=" * 60)
    print(f"  Concluído: {total_ok}/{len(EXEMPLOS)} análises salvas no histórico.")
    print("=" * 60)

    # Verifica o estado final do banco
    try:
        with urllib.request.urlopen(
            f"{BASE_URL}/api/history/stats/summary", timeout=5
        ) as r:
            stats = json.loads(r.read())
            print(f"\n  📊 Estatísticas finais:")
            print(f"     Total no banco : {stats['total_analyses']}")
            print(f"     Média de alertas: {stats['avg_alerts']}")
    except Exception as e:
        print(f"  [stats erro] {e}")


if __name__ == "__main__":
    main()
