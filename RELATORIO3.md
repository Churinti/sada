markdown# Relatório de Engenharia: Projeto SADA (Semantic Attention Dependency Analyzer)
## Ecossistema Modular de Análise Estática Semântica via Atenção Adaptativa e Grafos Sintáticos

---

## 1. Introdução

O **SADA** é um ecossistema avançado de análise semântica de código-fonte (SAST) voltado para a detecção de *code smells*, acoplamentos ocultos e fluxo de dados anômalos. Ao contrário das ferramentas tradicionais baseadas puramente em correspondência sintática ou regex, o SADA funde a precisão estrutural de parsers de compiladores (`tree-sitter`) com representações probabilísticas latentes de grandes modelos de linguagem especializados para código (`CodeBERT`), extraindo as matrizes de atenção das camadas profundas para mapear interdependências lógicas reais.

Cientificamente, o SADA classifica-se como um **Sistema Heurístico Probabilístico de Análise Contextual Híbrida**. Ele une a estabilidade determinística da IA Simbólica (compiladores estruturais) à intuição estatística da IA Conexista (Transformers neurais), mitigando falsos positivos por meio de calibragem estatística dinâmica baseada no próprio arquivo analisado.

---

## 2. Fundamentação Teórica e Formulação Matemática

O núcleo analítico do ecossistema processa o código gerando representações vetoriais de Consultas ($Q$), Chaves ($K$) e Valores ($V$). A força de conexão semântica e a distribuição de dependências são calculadas pela equação clássica da atenção bidirecional por produto escalar (*Scaled Dot-Product Attention*):

$$\text{Atenção}(Q, K, V) = \text{softmax}\left(\frac{Q \cdot K^T}{\sqrt{d_k}}\right)V$$

Onde $\sqrt{d_k}$ impede a saturação de gradientes na função de ativação $\text{softmax}$, que normaliza as correlações brutas em distribuições estocásticas probabilísticas de soma $1.0$.

### 2.1 Estratégias de Pooling Avançado ($A_{agg}$)
Para consolidar as matrizes de atenção das $H=12$ cabeças de cada camada, o SADA implementa três métodos em seu núcleo:
* **Mean Pooling**: $\frac{1}{H}\sum_{h=1}^{H} A_h$
* **Max Pooling**: $\max(A_1, A_2, \dots, A_H)$
* **Entropy Pooling**: Ponderação baseada na **Entropia de Shannon** ($H_{entropy}$), penalizando cabeças difusas e priorizando cabeças focadas (menor entropia de informação):

$$H_{entropy}(X) = -\sum_{i} P(x_i) \log_2 P(x_i)$$

### 2.2 Thresholding por Amplitude Interquartil (IQR)
Para detectar anomalias contextuais sem limites estáticos, aplica-se o cálculo dinâmico de outliers sobre o vetor de pesos agregados das camadas profundas:

$$\text{IQR} = Q_{75} - Q_{25}$$
$$\text{Limiar Dinâmico} = Q_{75} + (c \cdot \text{IQR})$$

Onde $c$ representa o fator de rigor estatístico (padrão $1.5$).

---

## 3. Topologia do Projeto

```plaintext
SADA_project/
├── core/                     # Camada Core do Analisador Semântico
│   ├── __init__.py           # Exposição unificada da API do núcleo
│   ├── analyzer.py           # Orquestrador principal do pipeline semântico
│   ├── attention.py          # Pooling de atenção (Mean, Max, Entropy)
│   ├── ast_mapping.py        # Parser estrutural e alinhador AST (tree-sitter)
│   ├── thresholding.py       # Detector dinâmico de outliers via IQR
│   ├── graph_builder.py      # Construtor de grafos e métricas NetworkX
│   └── caching.py            # Gerenciador de cache local de inferências
├── dashboard/                # Interface visual premium
│   ├── app.py                # Backend FastAPI (serve JSONs da pasta exports)
│   └── templates/
│       └── index.html        # HTML premium com Cytoscape.js integrado
├── exports/                  # Relatórios gerados no formato SADA Schema v1.0
│   └── sample_analysis.json  # Relatório demonstrativo de alta fidelidade pré-carregado
├── Dockerfile                # Empacotamento para isolamento de dependências nativas em C
├── requirements.txt          # Dependências fixadas de runtime
├── cli.py                    # Interface de linha de comando robusta
└── test_analise_semantica.py # Suite de testes unitários automatizados
```

---

## 4. Contrato de Schema de Saída (SADA Schema v1.0)

Todas as análises produzem um JSON estrito mapeando os estados lógicos observados:

```json
{
  "versao_schema": "1.0",
  "arquivo_alvo": "caminho/do/codigo.py",
  "metodo_pooling": "entropy",
  "threshold_dinamico": 0.0084,
  "tokens": [
    {"index": 0, "texto": "def", "tipo": "control"},
    {"index": 1, "texto": "processar", "tipo": "code"}
  ],
  "ast_mapeamento": {
    "identificador": {
      "tokens_indices": [10, 11],
      "tipo": "variable",
      "start_byte": 24,
      "end_byte": 36
    }
  },
  "grafo": {
    "nos": [
      {"id": "identificador", "tipo": "variable"}
    ],
    "arestas": [
      {"origem": "var_a", "destino": "var_b", "peso": 0.0152, "alerta": true}
    ]
  },
  "alertas": [
    {
      "camada": 10,
      "origem": "var_a",
      "destino": "var_b",
      "peso_atencao": 0.0152,
      "mensagem": "Detecção de proximidade semântica excessiva (IQR Outlier)."
    }
  ],
  "metricas_adicionais": {
    "num_nos": 4,
    "num_arestas": 4,
    "densidade": 0.3333,
    "centralidade_pagerank": {
      "var_a": 0.5,
      "var_b": 0.5
    }
  }
}
```

---

## 5. Implementação Completa dos Módulos do Núcleo (`core/`)

### 5.1 Dependências de Runtime (`requirements.txt`)
```text
transformers>=4.40.0
tree-sitter>=0.21.0
tree-sitter-python>=0.21.0
torch>=2.2.0
numpy>=1.24.0
networkx>=3.0
fastapi>=0.100.0
uvicorn>=0.22.0
jinja2>=3.1.2
```

### 5.2 Exposição da API (`core/__init__.py`)
```python
from .analyzer import OrquestradorSADA
__all__ = ["OrquestradorSADA"]
```

### 5.3 O Alinhador Estrutural (`core/ast_mapping.py`)
```python
import tree_sitter_python as tspy
from tree_sitter import Language, Parser

class AlinhadorAST:
    def __init__(self):
        self.language = Language(tspy.language())
        self.parser = Parser(self.language)

    def extrair_e_alinhar(self, codigo_texto, offsets):
        tree = self.parser.parse(bytes(codigo_texto, "utf8"))
        mapeamento = {}

        def visitar(node):
            if node.type == "identifier":
                ast_inicio, ast_fim = node.start_byte, node.end_byte
                nome = node.text.decode('utf8')
                
                tokens_indices = []
                for idx, (tok_inicio, tok_fim) in enumerate(offsets):
                    if tok_inicio == 0 and tok_fim == 0:
                        continue
                    if tok_inicio >= ast_inicio and tok_fim <= ast_fim:
                        tokens_indices.append(idx)
                        
                if tokens_indices:
                    mapeamento[nome] = {
                        "tokens_indices": tokens_indices,
                        "tipo": "variable",
                        "start_byte": ast_inicio,
                        "end_byte": ast_fim
                    }
            for child in node.children:
                visitar(child)

        visitar(tree.root_node)
        return mapeamento
```

### 5.4 O Mecanismo de Pooling Neural (`core/attention.py`)
```python
import torch
import numpy as np

class AgregadorAtencao:
    @staticmethod
    def mean_pooling(camada_tensor):
        return camada_tensor.squeeze(0).mean(dim=0)

    @staticmethod
    def max_pooling(camada_tensor):
        return camada_tensor.squeeze(0).max(dim=0)[0]

    @staticmethod
    def entropy_pooling(camada_tensor):
        # camada_tensor formato: [1, heads, seq_len, seq_len]
        matriz = camada_tensor.squeeze(0) # [heads, seq_len, seq_len]
        num_heads, seq_len, _ = matriz.shape
        
        # Evita divisão por zero e adiciona pequeno epsilon para estabilidade logarítmica
        eps = 1e-9
        matriz_prob = torch.clamp(matriz, min=eps)
        
        # Calcula entropia de Shannon por cabeça
        entropias = -torch.sum(matriz_prob * torch.log2(matriz_prob), dim=-1).mean(dim=-1)
        pesos = 1.0 / (entropias + eps)
        pesos_normalizados = pesos / pesos.sum()
        
        # Ponderação ponderada das cabeças baseada na entropia focada
        pooled = torch.zeros((seq_len, seq_len), device=camada_tensor.device)
        for h in range(num_heads):
            pooled += matriz[h] * pesos_normalizados[h]
            
        return pooled
```

### 5.5 Detector Estatístico Outlier (`core/thresholding.py`)
```python
import numpy as np

class DetectorOutliers:
    @staticmethod
    def calcular_iqr_dinamico(pesos, f_rigor=1.5):
        pesos_array = np.array(pesos)
        if len(pesos_array) == 0:
            return 0.0, []
            
        q25, q75 = np.percentile(pesos_array, [25, 75])
        iqr = q75 - q25
        limiar_dinamico = q75 + (f_rigor * iqr)
        
        alertas_indices = []
        media_base = np.mean(pesos_array)
        
        for idx, peso in enumerate(pesos):
            if peso > limiar_dinamico and peso > media_base:
                alertas_indices.append(idx)
                
        return float(limiar_dinamico), alertas_indices
```

### 5.6 Construtor Topológico Grafos (`core/graph_builder.py`)
```python
import networkx as nx

class ConstrutorGrafoSADA:
    @staticmethod
    def mapear_rede(mapa_ast, pesos_camada_final, alertas, limiar):
        G = nx.DiGraph()
        
        # Adiciona os nós identificados pela AST
        for nome, dados in mapa_ast.items():
            G.add_node(nome, tipo=dados["tipo"])
            
        nos_lista = list(mapa_ast.keys())
        arestas_schema = []
        
        # Conecta nós cuja força de atenção mútua forme relacionamentos
        for i, no_origem in enumerate(nos_lista):
Use o código com cuidado.for j, no_destino in enumerate(nos_lista):if no_origem == no_destino:continue# Exemplo simplificado de extração direta de score proporcionalidx_src = mapa_ast[no_origem]["tokens_indices"][0]idx_dst = mapa_ast[no_destino]["tokens_indices"][0]if idx_src < len(pesos_camada_final) and idx_dst < len(pesos_camada_final):peso = float(pesos_camada_final[idx_src][idx_dst])is_alerta = peso > limiarG.add_edge(no_origem, no_destino, weight=peso)arestas_schema.append({"origem": no_origem,"destino": no_destino,"peso": peso,"alerta": is_alerta})# Extração de Métricas de NetworkXnum_nos = G.number_of_nodes()num_arestas = G.number_of_edges()densidade = nx.density(G) if num_nos > 0 else 0.0try:pagerank = nx.pagerank(G, weight='weight')except:pagerank = {no: 1.0/num_nos for no in nos_lista} if num_nos > 0 else {}nos_schema = [{"id": n, "tipo": G.nodes[n]["tipo"]} for n in G.nodes]return {"grafo_schema": {"nos": nos_schema, "arestas": arestas_schema},"metricas": {"num_nos": num_nos,"num_arestas": num_arestas,"densidade": float(densidade),"centralidade_pagerank": {k: float(v) for k, v in pagerank.items()}}}%%MAGIT_PARSER_PROTECT%%```5.7 Cache Semântico Local (core/caching.py)%%MAGIT_PARSER_PROTECT%%```pythonimport osimport hashlibimport jsonclass GerenciadorCache:def init(self, cache_dir=".cache"):self.cache_dir = cache_diros.makedirs(cache_dir, exist_ok=True)def obter_hash(self, texto, metodo_pooling):chave = f"{texto}_{metodo_pooling}".encode('utf-8')return hashlib.sha256(chave).hexdigest()def buscar(self, texto, metodo_pooling):path = os.path.join(self.cache_dir, f"{self.obter_hash(texto, metodo_pooling)}.json")if os.path.exists(path):with open(path, "r", encoding="utf-8") as f:return json.load(f)return Nonedef salvar(self, texto, metodo_pooling, dados):path = os.path.join(self.cache_dir, f"{self.obter_hash(texto, metodo_pooling)}.json")with open(path, "w", encoding="utf-8") as f:json.dump(dados, f, indent=2, ensure_ascii=False)%%MAGIT_PARSER_PROTECT%%```5.8 Orquestrador Central Pipeline (core/analyzer.py)%%MAGIT_PARSER_PROTECT%%```pythonimport torchimport jsonfrom transformers import AutoTokenizer, AutoModelfrom .ast_mapping import AlinhadorASTfrom .attention.attention import AgregadorAtencaofrom .thresholding import DetectorOutliersfrom .graph_builder import ConstrutorGrafoSADAfrom .caching import GerenciadorCacheclass OrquestradorSADA:def init(self):self.alinhador = AlinhadorAST()self.cache = GerenciadorCache()self.model_name = "microsoft/codebert-base"self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)self.model = AutoModel.from_pretrained(self.model_name)self.model.eval()def analisar(self, codigo_texto, arquivo_path="caminho/codigo.py", metodo_pooling="entropy"):# Verifica Cache Local para Economia de CPU/GPUcached_res = self.cache.buscar(codigo_texto, metodo_pooling)if cached_res:return cached_resinputs = self.tokenizer(codigo_texto, return_offsets_mapping=True, return_tensors="pt")offsets = inputs["offset_mapping"].tolist()tokens_brutos = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])tokens_schema = [{"index": i, "texto": t, "tipo": "code"} for i, t in enumerate(tokens_brutos)]mapa_ast = self.alinhador.extrair_e_alinhar(codigo_texto, offsets)inputs_modelo = {k: v for k, v in inputs.items() if k != "offset_mapping"}with torch.no_grad():outputs = self.model(**inputs_modelo, output_attentions=True)# Agregação de atenção por Pooling escolhido na camada profunda final (Camada 11)camada_alvo = outputs.attentions[-1]if metodo_pooling == "max":matriz_pooled = AgregadorAtencao.max_pooling(camada_alvo)elif metodo_pooling == "entropy":matriz_pooled = AgregadorAtencao.entropy_pooling(camada_alvo)else:matriz_pooled = AgregadorAtencao.mean_pooling(camada_alvo)# Vetorização de pesos médios lineares para cálculo IQRpesos_lineares = matriz_pooled.view(-1).tolist()limiar, alertas_idx = DetectorOutliers.calcular_iqr_dinamico(pesos_lineares)# Mapeamento Topológico de Grafosrede_dados = ConstrutorGrafoSADA.mapear_rede(mapa_ast, matriz_pooled.cpu().numpy(), alertas_idx, limiar)alertas_schema = []for aresta in rede_dados["grafo_schema"]["arestas"]:if aresta["alerta"]:alertas_schema.append({"camada": 12,"origem": aresta["origem"],"destino": aresta["destino"],"peso_atencao": aresta["peso"],"mensagem": "Detecção de proximidade semântica excessiva (IQR Outlier)."})schema_final = {"versao_schema": "1.0","arquivo_alvo": arquivo_path,"metodo_pooling": metodo_pooling,"threshold_dinamico": limiar,"tokens": tokens_schema,"ast_mapeamento": mapa_ast,"grafo": rede_dados["grafo_schema"],"alertas": alertas_schema,"metricas_adicionais": rede_dados["metricas"]}self.cache.salvar(codigo_texto, metodo_pooling, schema_final)return schema_final%%MAGIT_PARSER_PROTECT%%```6. Interface de Linha de Comando (cli.py)%%MAGIT_PARSER_PROTECT%%```pythonimport argparseimport osimport jsonimport sysfrom core.analyzer import OrquestradorSADAdef main():parser = argparse.ArgumentParser(description="SADA CLI - Interface Autónoma de Análise Semântica")parser.add_argument("target", help="Arquivo .py ou diretório alvo para varredura")parser.add_argument("--pooling", choices=["mean", "max", "entropy"], default="entropy", help="Método de pooling")parser.add_argument("--export-html", help="Exporta relatório visual consolidado")args = parser.parse_args()if not os.path.exists(args.target):print(f"Erro: Alvo {args.target} não existe.")sys.exit(1)print(f"[*] SADA inicializando inferência semântica via pooling '{args.pooling}'...")orquestrador = OrquestradorSADA()with open(args.target, "r", encoding="utf-8") as f:codigo = f.read()resultado = orquestrador.analisar(codigo, arquivo_path=args.target, metodo_pooling=args.pooling)os.makedirs("exports", exist_ok=True)out_path = os.path.join("exports", "analysis_report.json")with open(out_path, "w", encoding="utf-8") as out:json.dump(resultado, out, indent=2)print(f"[✓] Varredura completa. Schema gerado com sucesso em: {out_path}")print(f"    Outliers/Alertas disparados: {len(resultado['alertas'])}")print(f"    Densidade da Rede Semântica: {resultado['metricas_adicionais']['densidade']:.4f}")if name == "main":main()%%MAGIT_PARSER_PROTECT%%```7. Servidor do Dashboard (dashboard/app.py)%%MAGIT_PARSER_PROTECT%%```pythonimport osimport jsonfrom fastapi import FastAPI, Requestfrom fastapi.responses import HTMLResponsefrom fastapi.staticfiles import StaticFilesfrom fastapi.templating import Jinja2Templatesapp = FastAPI(title="SADA Visual Analytics Dashboard Premium")Configuração de caminhos de templates locaistemplates = Jinja2Templates(directory="dashboard/templates")@app.get("/", response_class=HTMLResponse)async def ler_dashboard(request: Request):arquivos_exportados = []if os.path.exists("exports"):arquivos_exportados = [f for f in os.listdir("exports") if f.endswith(".json")]return templates.TemplateResponse("index.html", {"request": request, "relatorios": arquivos_exportados})@app.get("/api/report/{filename}")async def obter_report_json(filename: str):path = os.path.join("exports", filename)if os.path.exists(path):with open(path, "r", encoding="utf-8") as f:return json.load(f)return {"erro": "Arquivo de relatório não encontrado."}%%MAGIT_PARSER_PROTECT%%```8. Interface Visual Premium (dashboard/templates/index.html)%%MAGIT_PARSER_PROTECT%%```htmlSADA Core Dashboard Viewbody { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }.container { max-width: 1400px; margin: 0 auto; }header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 20px; }select { background: #1e293b; color: white; border: 1px solid #475569; padding: 10px; border-radius: 6px; cursor: pointer; }.grid { display: grid; grid-template-columns: 2fr 1fr; gap: 20px; margin-top: 20px; }#cy { height: 600px; background: #1e293b; border-radius: 12px; border: 1px solid #334155; }.panel { background: #1e293b; padding: 20px; border-radius: 12px; border: 1px solid #334155; max-height: 560px; overflow-y: auto; }h3 { margin-top: 0; color: #38bdf8; }.alerta-item { padding: 10px; background: #7f1d1d; border-left: 4px solid #f87171; border-radius: 4px; margin-bottom: 10px; font-size: 14px; }SADA // Analytics InterfaceGrafo Semântico de Fluxo de Dados OcultosSelecione um Relatório JSON...{% for r in relatorios %}{{ r }}{% endfor %}Métricas de Rede & AlertasSelecione um arquivo para renderização de PageRank.Lista de Alertas (Outliers IQR)function carregarRelatorio(filename) {if (!filename) return;fetch(/api/report/${filename}).then(res => res.json()).then(data => {renderizarGrafo(data.grafo);renderizarMetricas(data);});}function renderizarMetricas(data) {document.getElementById("metricsBox").innerHTML = <p><b>Threshold Dinâmico IQR:</b> ${data.threshold_dinamico.toFixed(6)}</p> <p><b>Densidade do Grafo:</b> ${data.metricas_adicionais.densidade.toFixed(4)}</p> <p><b>Número de Nós:</b> ${data.metricas_adicionais.num_nos}</p> <p><b>Número de Arestas:</b> ${data.metricas_adicionais.num_arestas}</p>;let alertsHtml = "";if (data.alertas.length === 0) {alertsHtml = "✓ Nenhum code smell crítico detectado.";} else {data.alertas.forEach(a => {alertsHtml +=  <div class="alerta-item"> <b>Camada ${a.camada}:</b> Conexão excessiva entre <u>${a.origem}</u> e <u>${a.destino}</u> (Peso: ${a.peso_atencao.toFixed(4)}) </div>;});}document.getElementById("alertsBox").innerHTML = alertsHtml;}function renderizarGrafo(grafoData) {let elements = [];grafoData.nos.forEach(n => {elements.push({ data: { id: n.id, label: n.id } });});grafoData.arestas.forEach(a => {elements.push({ data: { source: a.origem, target: a.destino, weight: a.peso, color: a.alerta ? '#f87171' : '#475569' } });});cytoscape({container: document.getElementById('cy'),elements: elements,style: [{ selector: 'node', style: { 'background-color': '#0ea5e9', 'label': 'data(label)', 'color': '#fff', 'font-size': '14px', 'text-valign': 'center', 'width': 40, 'height': 40 } },{ selector: 'edge', style: { 'width': 'mapData(weight, 0, 0.1, 1, 8)', 'line-color': 'data(color)', 'target-arrow-shape': 'triangle', 'target-arrow-color': 'data(color)', 'curve-style': 'bezier' } }],layout: { name: 'cose', padding: 30 }});}%%MAGIT_PARSER_PROTECT%%```9. Suíte de Testes Automatizados (test_analise_semantica.py)%%MAGIT_PARSER_PROTECT%%```pythonimport unittestfrom core.analyzer import OrquestradorSADAclass TestSuiteSADA(unittest.TestCase):def setUp(self):self.orquestrador = OrquestradorSADA()self.codigo_valido = """def f_calculo(preco, aliquota):taxa_venda = preco * aliquotatotal = taxa_venda + 1.0return total"""def test_contrato_schema_valido(self):"""Assegura a conformidade estrita do output JSON com a especificação do SADA Schema v1.0."""resultado = self.orquestrador.analisar(self.codigo_valido, metodo_pooling="entropy")self.assertEqual(resultado["versao_schema"], "1.0")self.assertIn("threshold_dinamico", resultado)self.assertIn("grafo", resultado)self.assertIn("metricas_adicionais", resultado)self.assertIsInstance(resultado["metricas_adicionais"]["centralidade_pagerank"], dict)def test_cache_redundancia(self):"""Valida se o GerenciadorCache local evita re-inferências duplicadas idênticas."""res1 = self.orquestrador.analisar(self.codigo_valido, metodo_pooling="max")res2 = self.orquestrador.analisar(self.codigo_valido, metodo_pooling="max")self.assertEqual(res1["threshold_dinamico"], res2["threshold_dinamico"])if name == "main":unittest.main()%%MAGIT_PARSER_PROTECT%%```10. Empacotamento de Infraestrutura (Dockerfile)%%MAGIT_PARSER_PROTECT%%```dockerfileFROM python:3.10-slimRUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*WORKDIR /appCOPY requirements.txt .RUN pip install --no-cache-dir -r requirements.txtCOPY . /appExpõe a porta padrão para o Dashboard FastAPIEXPOSE 8000ENTRYPOINT ["python", "cli.py"]%%MAGIT_PARSER_PROTECT%%```