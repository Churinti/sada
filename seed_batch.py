"""seed_batch.py — Submete as 5 análises restantes para o histórico SADA."""
import urllib.request, json, time

BASE = "http://127.0.0.1:8080"

EXEMPLOS = [
    ("grafo_dependencias.py", "mean", '''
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
'''),
    ("classificador_knn.py", "mean", '''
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
'''),
    ("analisador_ast.py", "entropy", '''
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
'''),
    ("embedding_manager.py", "mean", '''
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
'''),
    ("pipeline_transformers.py", "mean", '''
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
'''),
]


def submeter_e_aguardar(nome, pooling, codigo, num, total):
    print(f"\n[{num}/{total}] {nome} (pooling={pooling})")
    payload = json.dumps({
        "codigo": codigo,
        "pooling": pooling,
        "arquivo_nome": nome,
    }).encode()
    req = urllib.request.Request(
        BASE + "/api/analyze", data=payload,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        aid = json.loads(r.read())["analysis_id"]
    print(f"  ID: {aid[:8]}...")

    for _ in range(150):
        time.sleep(2)
        with urllib.request.urlopen(BASE + "/api/analyze/" + aid, timeout=5) as r:
            st = json.loads(r.read())
        prog, status = st.get("progress", 0), st.get("status", "")
        print(f"  [{prog:3d}%] {status:<15}", end="\r", flush=True)
        if status == "completed":
            print(f"  [100%] OK concluido!          ")
            return True
        elif status == "error":
            print(f"  [ERR] {st.get('message','')[:60]}")
            return False
    print("  [TIMEOUT]")
    return False


def main():
    ok = 0
    for i, (nome, pooling, codigo) in enumerate(EXEMPLOS, 2):
        if submeter_e_aguardar(nome, pooling, codigo, i, 6):
            ok += 1
        time.sleep(0.5)

    print(f"\n{'='*50}")
    print(f"  Concluídas: {ok}/{len(EXEMPLOS)} adicionais  (+ 1 anterior = {ok+1}/6 total)")

    with urllib.request.urlopen(BASE + "/api/history/stats/summary", timeout=5) as r:
        stats = json.loads(r.read())
    print(f"\n[ESTATISTICAS] Banco de dados:")
    print(f"     Total de analises : {stats['total_analyses']}")
    print(f"     Media de alertas  : {stats['avg_alerts']}")
    print(f"     Primeira analise  : {stats['first_analysis']}")
    print(f"     Ultima analise    : {stats['last_analysis']}")
    print("="*50)


if __name__ == "__main__":
    main()
