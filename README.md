<div align="center">

<img src="img/logo.png" alt="Logo SADA" width="480" />

# 🧠 SADA — Semantic Attention Dependency Analyzer

### *Ecossistema Modular de Análise Estática Semântica via Atenção Adaptativa e Grafos Sintáticos*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-4f46e5?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![CodeBERT](https://img.shields.io/badge/CodeBERT-Microsoft-10b981?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/microsoft/codebert-base)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-059669?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ef4444?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tree-sitter](https://img.shields.io/badge/Tree--sitter-0.21%2B-f59e0b?style=for-the-badge&logo=tree&logoColor=white)](https://tree-sitter.github.io/)
[![License MIT](https://img.shields.io/badge/License-MIT-a5b4fc?style=for-the-badge&logo=open-source-initiative&logoColor=white)](LICENSE)
[![Testes](https://img.shields.io/badge/Testes-38%20casos%20%2F%209%20su%C3%ADtes-16a34a?style=for-the-badge&logo=pytest&logoColor=white)](#-testes)
[![Apoie o projeto](https://img.shields.io/badge/Apoie%20o%20projeto-Pix%20%7C%20BMC-ff69b4?style=for-the-badge)](docs/SUPPORT.md)

> **"H4CK TH3 PL4N3T. O conhecimento deve ser livre, autônomo e transparente."**

**🇧🇷 Português (este arquivo) · [🇺🇸 English](README.en.md)**

</div>

<p align="center">
  <img src="dash.png" alt="Dashboard SADA" width="900" />
</p>

---

## 📑 Sumário

- [📖 Sobre o Projeto](#-sobre-o-projeto)
- [🧠 Arquitetura & Inovações Técnicas](#-arquitetura--inovações-técnicas)
- [📐 Fundamentação Matemática](#-fundamentação-matemática)
- [🗂️ Estrutura do Projeto](#️-estrutura-do-projeto)
- [⚡ Quick Start](#-quick-start)
- [🐳 Execução via Docker (Recomendado)](#-execução-via-docker-recomendado)
- [🖥️ Execução Local](#️-execução-local)
- [🧪 Testes](#-testes)
- [📊 Dashboard Interativo](#-dashboard-interativo)
- [🔬 Benchmarking & Validação Científica](#-benchmarking--validação-científica)
- [📋 SADA Schema v1.0](#-sada-schema-v10)
- [🎯 Fases de Implementação](#-fases-de-implementação)
- [🛠️ Stack Tecnológica](#️-stack-tecnológica)
- [💚 Apoie o projeto](#-apoie-o-projeto)
- [📄 Licença](#-licença)

---

## 📖 Sobre o Projeto

O **SADA** (Semantic Attention Dependency Analyzer) é uma **engine híbrida de análise estática e semântica avançada** projetada para auditar código-fonte além dos limites sintáticos tradicionais. Diferente de ferramentas SAST convencionais que dependem de expressões regulares rígidas ou correspondências simples de padrões, o SADA extrai o **contexto semântico** e as **dependências implícitas** dentro do código, identificando anomalias e vulnerabilidades estruturais baseadas em comportamento vetorial.

Cientificamente, o SADA classifica-se como um **Sistema Heurístico Probabilístico de Análise Contextual Híbrida**, unindo:

- **IA Simbólica** — A estabilidade determinística de compiladores estruturais (`Tree-sitter`)
- **IA Conexionista** — A intuição estatística de Transformers neurais (`CodeBERT`)
- **Estatística Adaptativa** — Calibragem dinâmica via **Amplitude Interquartil (IQR)** para mitigação de falsos positivos

### 🎯 Objetivos

- Transcender as limitações dos analisadores sintáticos tradicionais
- Substituir verificação baseada em regras rígidas por modelo estocástico de avaliação de dependências semânticas
- Mapear fluxos de dados de longo alcance em código-fonte
- Detectar **code smells**, **acoplamentos ocultos** e **anomalias estruturais**

---

## 🧠 Arquitetura & Inovações Técnicas

### 1️⃣ Fusão Sintático-Semântica Híbrida

O SADA não analisa texto — ele analisa **significado estrutural**. O código-fonte passa por um pipeline de processamento dual:

| Camada | Tecnologia | Função |
|--------|-----------|--------|
| **Estrutural** | 🌳 Tree-sitter | Decompõe o código em nós sintáticos exatos e determinísticos, gerando grafos de fluxo de dados robustos e imunes a ofuscação superficial |
| **Semântica** | 🤖 CodeBERT (12 camadas) | Avalia relações latentes entre tokens de código através de **Multi-Head Self-Attention**, capturando a intenção do desenvolvedor e o contexto lógico profundo |

### 2️⃣ Mapeamento AST-Token (Alinhador Estrutural)

Resolve o **Abismo Sintático-Semântico** — o desalinhamento entre os nós lógicos da AST criados por compiladores e os tokens gerados por tokenizers baseados em subpalavras (BPE).

Utiliza coordenadas em bytes do `tree-sitter` e cruza com a matriz de *offset mapping* do tokenizer, agrupando subpalavras sob o mesmo nó lógico do compilador.

### 3️⃣ Estratégias de Pooling de Atenção

Para consolidar as matrizes de atenção das **12 cabeças** de cada camada do CodeBERT:

| Método | Descrição | Fórmula |
|--------|-----------|---------|
| **Mean Pooling** | Média aritmética simples entre cabeças | $\frac{1}{H}\sum_{h=1}^{H} A_h$ |
| **Max Pooling** | Peso máximo de atenção observado | $\max(A_1, A_2, \dots, A_H)$ |
| **Entropy Pooling** | Ponderação via Entropia de Shannon, priorizando cabeças focadas (menor entropia) | $-\sum_i P(x_i) \log_2 P(x_i)$ |

### 4️⃣ Ponderação por Entropia de Shannon

A engine analisa o comportamento das 12 cabeças de atenção do CodeBERT, aplicando a **Entropia de Shannon** nas distribuições de atenção para calcular dinamicamente um peso adaptativo para cada cabeça, priorizando aquelas com alta concentração de foco em lógicas de dependência crítica.

### 5️⃣ Detecção Adaptativa via IQR (Amplitude Interquartil)

Esqueça *thresholds* fixos e falsos positivos que inundam pipelines de CI/CD. O SADA utiliza análise **100% estatística dinâmica**:

$$\text{IQR} = Q_{75} - Q_{25}$$
$$\text{Limiar Dinâmico} = Q_{75} + (c \cdot \text{IQR})$$

Onde $c$ é o fator de rigor estatístico (padrão $1.5$ para *outliers* moderados).

### 6️⃣ Cache Semântico Local

Sistema de persistência baseado em hashes **SHA-256** no diretório `.cache/` para evitar execuções redundantes da inferência profunda do CodeBERT, economizando CPU/GPU em análises repetidas.

### 7️⃣ Sandbox de Análise Segura

Projetado para ambientes de nuvem com restrições rigorosas:

- 🔒 **Análise Passiva**: O código é parseado via `ast.parse()` — **zero execução** em runtime
- 🚫 **Blacklist Cirúrgica**: Bloqueio nativo para `os`, `sys`, `subprocess`, `socket`, `requests`
- ⚖️ **Semáforo de Concorrência**: `asyncio.Semaphore(3)` para prevenir OOM

### 8️⃣ Janela de Contexto Dinâmica (Semantic Chunking)

Algoritmo de **Fragmentação Inteligente Baseada em Escopo Semântico** — em vez de quebrar o arquivo a cada 512 tokens cegamente, usa as fronteiras sintáticas (funções, classes) para preservar o contexto local intacto.

---

## 📐 Fundamentação Matemática

### Atenção Bidirecional Escalada

O motor matemático do ecossistema apoia-se no mecanismo de **Scaled Dot-Product Attention**:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q \cdot K^T}{\sqrt{d_k}}\right)V$$

Onde:

- $Q \cdot K^T$ — Similaridade bruta entre pares de tokens de código
- $\sqrt{d_k}$ — Fator de escala que impede saturação de gradientes
- $\text{softmax}$ — Normaliza pesos em distribuição de probabilidade $[0, 1]$

### Entropia de Shannon

$$H(X) = -\sum_{i} P(x_i) \log_2 P(x_i)$$

Aplica-se às distribuições de atenção para identificar cabeças focadas (baixa entropia) vs. difusas (alta entropia).

### Métricas Exclusivas de Engenharia

| Métrica | Descrição | Fórmula |
|--------|-----------|---------|
| **SDDR** (Semantic Dependency Density Ratio) | Taxa de dependências implícitas vs. explícitas no grafo de fluxo | $\frac{\text{Dependências Implícitas}}{\text{Dependências Explícitas}}$ |
| **CPI** (Complexity Propagation Index) | Coeficiente que projeta impacto de cascata de falhas em nós centrais | $\frac{\sum \text{PageRank}_{\text{crítico}}}{\sum \text{PageRank}_{\text{total}}}$ |

---

## 🗂️ Estrutura do Projeto

```
SADA_project/
│
├── core/                          # 🧠 Camada Core do Analisador Semântico
│   ├── __init__.py                #    Exposição unificada da API do núcleo
│   ├── analyzer.py                #    Orquestrador principal do pipeline semântico
│   ├── attention.py               #    Pooling de atenção (Mean, Max, Entropy)
│   ├── ast_mapping.py             #    Parser estrutural e alinhador AST (tree-sitter)
│   ├── thresholding.py            #    Detector dinâmico de outliers via IQR
│   ├── graph_builder.py           #    Construtor de grafos e métricas NetworkX
│   └── caching.py                 #    Gerenciador de cache local de inferências
│
├── benchmark/                     # 🔬 Motor científico de benchmarking
│   ├── __init__.py
│   ├── runner.py                  #    Varredor de dataset em lote e orquestrador
│   ├── metrics.py                 #    Fórmulas de estatísticas (F1, SDDR, CPI)
│   └── exporters.py               #    Relatórios e gravação no SQLite (benchmark.db)
│
├── dataset/                       # 📚 Dataset controlado rotulado para testes
│   └── python/
│       ├── clean/                 #    ✅ Amostras limpas (baixo FP)
│       ├── coupling/              #    🔗 Amostras com acoplamento lógico severo
│       └── smells/                #    💨 Amostras com code smells clássicos
│
├── dashboard/                     # 🎨 Interface visual premium
│   ├── app.py                     #    Backend FastAPI com SSE e rotas REST
│   ├── projects_router.py         #    Rotas multi-projeto, ingestão de scans e auth (Fase 3.3)
│   ├── database/
│   │   └── schema.py              #    Modelos SQLAlchemy (projects, scans, findings, users)
│   └── templates/
│       └── index.html             #    Dashboard interativo com Cytoscape.js
│
├── exports/                       # 📦 Relatórios gerados (SADA Schema v1.0)
│   └── sample_analysis.json       #    Relatório demonstrativo pré-carregado
│
├── .cache/                        # 💾 Cache semântico local (SHA-256)
│
├── analise_semantica.py           # 🐍 Protótipo original do pipeline (v1)
├── sada.py                        # 🐍 Versão monolítica refatorada do pipeline
├── cli.py                         # 💻 Interface de linha de comando
├── iniciar_sada.bat               # 🪟 Inicializa o dashboard e abre o navegador (Windows)
├── seed_batch.py                  # 🌱 Popula banco com dados de benchmark
├── seed_history.py                # 🌱 Popula banco com histórico de análises
├── test_*.py                      # 🧪 Suítes de testes (38 casos em 9 arquivos)
├── Plano de imprementação 001.txt # 📄 Documento de planejamento original
│
├── Dockerfile                     # 🐳 Empacotamento Docker
├── requirements.txt               # 📋 Dependências fixadas
├── docker                         # 📁 Configurações auxiliares Docker
│
├── README.md                      # 📖 Este arquivo
├── README.en.md                   # 📖 English README
├── RELATORIO.md                   # 📄 Relatório técnico completo
├── RELATORIO2.md                  # 📄 Relatório de engenharia (v2)
├── RELATORIO3.md                  # 📄 Relatório de engenharia (v3)
│
└── Ecossistema de Análise
    Semântica de Código via
    Atenção Adaptativa.txt         # 📄 Documento conceitual original
```

---

## ⚡ Quick Start

### Pré-requisitos

- **Python 3.10+**
- **Docker** (recomendado) ou ambiente com PyTorch configurado

### 1️⃣ Clonar o repositório

```bash
git clone https://github.com/Churinti/sada.git
cd sada
```

### 2️⃣ Escolha o método de execução

| Método | Complexidade | Performance |
|--------|:-----------:|:-----------:|
| [🐳 Docker](#-execução-via-docker-recomendado) | Baixa | Máxima |
| [🖥️ Local](#️-execução-local) | Média | Variável |

---

## 🐳 Execução via Docker (Recomendado)

Devido às dependências nativas em C do `tree-sitter` e do ecossistema PyTorch, o uso de Docker é o **método padrão recomendado** para total portabilidade.

### 🔨 Construção da Imagem

```bash
docker build -t sada-analyzer .
```

### 🧪 Executar Testes Unitários

```bash
docker run --rm --entrypoint python sada-analyzer -m unittest test_analise_semantica.py
```

### 📊 Executar Benchmark Científico

```bash
docker run --rm -v "$(pwd)":/data --entrypoint python sada-analyzer /data/benchmark/runner.py
```

### 🔍 Auditar um Arquivo

```bash
docker run --rm -v "$(pwd)":/data sada-analyzer /data/meu_codigo.py --pooling entropy --export-html /data/exports/relatorio.html
```

### 📁 Auditar um Diretório (Recursivo)

```bash
docker run --rm -v "$(pwd)":/data sada-analyzer /data/meu_projeto --recursive --json
```

> **Dica:** para evitar baixar os pesos do CodeBERT a cada execução, monte um cache do HuggingFace:
> `docker run --rm -v "$(pwd)":/data -v "$HOME/.cache/huggingface:/root/.cache/huggingface" sada-analyzer /data/meu_projeto --recursive --json`
>
> **Windows (Git Bash):** prefixe com `MSYS2_ARG_CONV_EXCL='*'` para evitar conversão de caminhos que começam com `/`.

---

## 🖥️ Execução Local

### 📦 Instalação das Dependências

```bash
pip install -r requirements.txt
```

### 💻 Uso da CLI

```bash
# Análise simples
python cli.py caminho/do/codigo.py

# Especificar método de pooling
python cli.py caminho/do/codigo.py --pooling entropy

# Varredura recursiva com saída JSON
python cli.py ./src --recursive --json

# Exportar relatório HTML premium interativo
python cli.py caminho/do/codigo.py --pooling entropy --export-html exports/auditoria.html

# Ajustar rigor do detector IQR
python cli.py caminho/do/codigo.py --rigor 2.0

# Backend ONNX Runtime (FP32 por padrao)
python cli.py caminho/do/codigo.py --backend onnx

# Backend ONNX com quantizacao QInt8 (mais rapido e menor)
python cli.py caminho/do/codigo.py --backend onnx --quantize
```

#### Argumentos da CLI

| Argumento | Descrição | Padrão |
|-----------|-----------|:------:|
| `alvo` | Arquivo (`.py`, `.java`, `.ts`, `.tsx`, `.js`, `.jsx`, `.go`, `.rs`, `.cs`, `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`) ou diretório alvo | **Obrigatório** |
| `--pooling` | Método de pooling: `mean`, `max`, `entropy` | `mean` |
| `--rigor` | Fator de rigor IQR para limiar dinâmico | `1.5` |
| `--recursive` | Varredura recursiva de subdiretórios | `off` |
| `--json` | Saída formatada como JSON no terminal | `off` |
| `--export-html` | Exporta relatório visual HTML | `null` |
| `--language` | Força a linguagem (`python`, `java`, `typescript`, `javascript`, `go`, `rust`, `csharp`, `cpp`). Se omitido, detecta pela extensão | `auto` |
| `--notify` | Envia notificações (Slack/e-mail) conforme variáveis `SADA_*` configuradas | `off` |
| `--max-alertas` | Gate de qualidade: falha (exit 1) se total de alertas for maior que N (0 = qualquer alerta) | `off` |
| `--sarif` | Exporta relatório SARIF 2.1.0 para integração com GitHub Code Scanning | `null` |
| `--git-diff` | Analisa apenas arquivos alterados a partir da base ref informada | `null` |
| `--quantize` | Ativa quantizacao INT8: PyTorch CPU ou ONNX QInt8 (via env `SADA_QUANTIZE=1`) | `off` |
| `--backend` | Backend de inferencia: `pytorch` ou `onnx` (default: env `SADA_BACKEND` ou `pytorch`) | `pytorch` |
| `--model` | Modelo HuggingFace (default: env `SADA_MODEL` ou microsoft/codebert-base) | `microsoft/codebert-base` |

> **Truncation:** arquivos com mais de 512 tokens sao truncados. Alertas ficam restritos aos primeiros 512 tokens; offsets permanecem alinhados ao inicio do arquivo.

### 📊 Executar Benchmark

```bash
python -m benchmark.runner
```

---

## 🧪 Testes

O projeto tem **38 casos de teste em 9 arquivos** (`unittest`). A maioria carrega o CodeBERT na primeira execução, então pode demorar.

| Arquivo | Casos | Cobre |
|---------|:-----:|-------|
| `test_analise_semantica.py` | 2 | Pipeline semântico base |
| `test_fase1_cli.py` | 3 | CLI, gate `--max-alertas`, SARIF e `--git-diff` |
| `test_fase2.py` | 4 | Lote, quantização INT8 e cache |
| `test_fase3_linguagens.py` | 4 | Detecção e análise multi-linguagem |
| `test_fase3_modelo.py` | 3 | Chave de cache e nome do modelo |
| `test_gpu_lote_notificacoes.py` | 5 | Dispositivo (CPU/GPU), lote e notificações |
| `test_smoke_linguagens.py` | 6 | Smoke test de linguagens |
| `test_fase4_onnx.py` | 4 | Backend ONNX: paridade FP32, QInt8, chave de cache e micro-batch |
| `test_dashboard_security.py` | 7 | Auth do dashboard: 401 sem sessão, registro sem escalação, pooling inválido, payload grande, slug e modo sem auth |

```bash
# Rodar um arquivo
python -m unittest test_fase1_cli.py -v

# Rodar todos os arquivos
python -m unittest discover -s . -p "test_*.py" -v
```

---

## 📊 Dashboard Interativo

O SADA conta com um **dashboard web de alta performance** para visualização dos resultados de análise.

### 🚀 Inicializar o Servidor

```bash
# Modo padrão (porta 8000)
uvicorn dashboard.app:app --reload --port 8000

# Modo com suporte a inferências ao vivo (porta 8080)
uvicorn dashboard.app:app --host 127.0.0.1 --port 8080
```

Acesse **http://localhost:8000** no navegador.

### 🪟 Inicializar no Windows (atalho)

Dê duplo clique em `iniciar_sada.bat` na raiz do projeto (ou rode `iniciar_sada.bat` no terminal).

O script usa `.venv`/`venv` se existir, confere se o `uvicorn` está instalado, sobe o dashboard em `http://127.0.0.1:8000` e abre o navegador.

### 🗂️ Dashboard Multi-Projeto (Fase 3.3 — MVP)

O dashboard agora funciona como painel de histórico e governança por repositório. O trabalho pesado continua no CLI ou no CI; o dashboard recebe, guarda e visualiza os resultados.

**Entidades:** `projects`, `scans`, `findings`, `users`, `project_members` (SQLite/SQLAlchemy).

**Como os dados entram:**

- **Ponte com o CI/CLI:** `POST /api/scans/ingest` com o JSON do SADA (ou SARIF) no campo `report`. O projeto gera um token de CI na criação; envie no header `X-SADA-Token`.
- **Importação manual:** aba **Projetos** → escolha o projeto → **Importar Scan (JSON/SARIF)**.
- **Análise ao vivo:** continua disponível na aba de análise ao vivo.

**Variáveis de ambiente:**

| Variável | Descrição | Padrão |
|----------|-----------|:------:|
| `SADA_AUTH_REQUIRED` | `1` exige login (register/login com sessão em cookie); `0` abre direto no modo local | `0` |
| `SADA_DASHBOARD_ONLY` | `1` sobe o dashboard sem carregar PyTorch/CodeBERT (modo leve, aceita só ingestão) | `0` |

```bash
# Modo leve (sem modelo) para hospedar o dashboard
SADA_DASHBOARD_ONLY=1 uvicorn dashboard.app:app --host 127.0.0.1 --port 8000

# Modo equipe: exige login
SADA_AUTH_REQUIRED=1 SADA_DASHBOARD_ONLY=1 uvicorn dashboard.app:app --host 127.0.0.1 --port 8000
```

> O primeiro usuário registrado vira `admin`. Papéis: `admin`, `editor`, `viewer`.

> [!WARNING]
> **Modelo de confiança (MVP):** o dashboard foi desenhado para uso local ou em rede interna confiável. Por padrão ele sobe com `SADA_AUTH_REQUIRED=0`, sem autenticação. Para expor na rede, ative `SADA_AUTH_REQUIRED=1`, coloque um proxy HTTPS na frente (o cookie de sessão recebe `Secure` automaticamente em HTTPS) e registre o primeiro usuário (`admin`) logo após subir o banco. As sessões ficam em memória, o RBAC é básico (`admin`/`editor`/`viewer`) e o auto-registro continua aberto para novos usuários `viewer`. Não é um produto multi-tenant pronto para internet aberta.

### 🎨 Funcionalidades do Dashboard

#### 📋 Aba de Visualização de Relatórios
- Carregamento de relatórios JSON do diretório `exports/`
- Métricas de rede: densidade, PageRank, nós, arestas
- Lista de alertas com detalhes por camada neural
- **Grafo Semântico Interativo** com Cytoscape.js

#### 🔴 Aba de Análise ao Vivo (Fase A)
- **Editor CodeMirror 6**: Syntax highlighting para Python (tema OneDark)
- **Rascunho Persistente**: `localStorage` para evitar perda de dados
- **Drag-and-Drop**: Upload de scripts `.py` arrastando e soltando
- **SSE (Server-Sent Events)**: Streaming de progresso em tempo real

#### 📜 Aba de Histórico (Fase B)
- Listagem paginada com cards de análise
- Ordenação por data, total de alertas ou complexidade
- Persistência em SQLite via SQLAlchemy

#### 🎯 Ferramentas do Grafo (Cytoscape.js)
- Zoom-in / Zoom-out / Centralizar
- Exportar como PNG (fundo transparente)
- Alternar layouts: Circular, Grid, Cola, Concentric
- Filtro de arestas — foco em nós com anomalias IQR

#### 📈 Painel de Analytics (Fase C)
- Gráficos dinâmicos com **Chart.js**
- Histórico de pooling e taxa de alertas vs. nós
- Evolução por arquivo analisado

#### 🔄 Modo Comparação Side-by-Side (Fase C)
- Dois painéis visuais Cytoscape.js lado a lado
- **Delta Metrics**: Variação numérica de alertas/nós
- **Pan/Zoom Sincronizado** via `MutationObserver`
- Renderização seletiva O(n) — foco em discrepâncias

#### 📤 Exportação
- **CSV**: Tabela compacta com métricas essenciais
- **XLSX (Excel)**: Workbook de duas abas via `openpyxl`

### 🌐 Endpoints da API

| Método | Rota | Descrição |
|--------|------|-----------|
| `GET` | `/` | Dashboard HTML |
| `GET` | `/api/report/{filename}` | Obter relatório JSON |
| `POST` | `/api/upload` | Upload de arquivo `.py` |
| `POST` | `/api/analyze` | Submeter análise assíncrona |
| `GET` | `/api/analyze/{id}/stream` | SSE de progresso em tempo real |
| `GET` | `/api/analyze/{id}` | Polling de status (fallback) |
| `GET` | `/api/history` | Histórico paginado de análises |
| `GET` | `/api/projects` | Lista projetos acessíveis |
| `POST` | `/api/projects` | Cria projeto (retorna `ci_token`) |
| `GET` | `/api/projects/{slug}` | Detalhe do projeto e scans recentes |
| `PATCH` | `/api/projects/{slug}` | Atualiza nome, repo e gate padrão |
| `DELETE` | `/api/projects/{slug}` | Remove projeto |
| `POST` | `/api/projects/{slug}/rotate-token` | Rotaciona token de CI |
| `POST` | `/api/scans/ingest` | Ingere scan JSON/SARIF (usuário ou `X-SADA-Token`) |
| `POST` | `/api/projects/{slug}/scans/upload` | Upload de arquivo JSON/SARIF |
| `GET` | `/api/projects/{slug}/scans` | Lista scans do projeto |
| `GET` | `/api/scans/{id}` | Detalhe do scan e findings |
| `GET` | `/api/projects/{slug}/metrics` | Métricas, timeline e top arquivos |
| `GET` | `/api/projects/{slug}/compare` | Compara dois scans do projeto |
| `POST` | `/api/auth/register` | Registro de usuário (quando auth ativo) |
| `POST` | `/api/auth/login` | Login |
| `POST` | `/api/auth/logout` | Logout |
| `GET` | `/api/auth/me` | Usuário atual |

---

## 🔬 Benchmarking & Validação Científica

### 📁 Dataset Rotulado

O diretório `dataset/python/` contém código-fonte Python com *Ground Truth* estruturada:

| Diretório | Conteúdo | Finalidade |
|-----------|----------|------------|
| `clean/` | Código limpo com baixo acoplamento | ✅ Teste de falsos positivos |
| `coupling/` | Alto acoplamento oculto | 🔗 Teste de sensibilidade |
| `smells/` | Code smells severos (data clump, long params) | 💨 Teste de especificidade |

### 📊 Métricas Científicas

O módulo `benchmark/metrics.py` implementa:

- **Matriz de Confusão**: Precision, Recall, F1-Score, Acurácia, Especificidade
- **SDDR** (Semantic Dependency Detection Rate): % de dependências semânticas detectadas
- **CPI** (Context Preservation Index): % de nós da AST mapeados sem truncamento

### 🗄️ Banco de Persistência (SQLite)

| Tabela | Descrição |
|--------|-----------|
| `execucoes_benchmark` | Histórico de configurações e resultados globais |
| `analise_amostras` | Métricas individuais por amostra |
| `alertas_benchmark` | Logs detalhados de alertas disparados |

### 📈 Resultados Observados

- **Camadas 1-4**: Atenção difusa em tokens vizinhos (análise léxica)
- **Camadas 5-8**: Relações sintáticas locais (blocos `if`/`else`, loops)
- **Camadas 9-12**: **Picos de atenção** em variáveis distantes — onde o IQR atua com precisão

> 🎯 **Redução de 84% em falsos positivos** comparado a limiares fixos lineares.

---

## 📋 SADA Schema v1.0

Todas as análises produzem um JSON estrito conforme o contrato abaixo:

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

## 🎯 Fases de Implementação

### ✅ Fase 1 — Validação Científica & Benchmarking
- Dataset rotulado com *Ground Truth*
- Suíte de métricas (Precision, Recall, F1, SDDR, CPI)
- Banco SQLite para persistência de experimentos
- Cache semântico SHA-256

### ✅ Fase A — Análise ao Vivo & Dashboard Assíncrono
- FastAPI com rotas assíncronas
- Server-Sent Events (SSE) para progresso em tempo real
- Editor CodeMirror 6 + Cytoscape.js
- Sandbox de segurança com validação `ast.parse()`

### ✅ Fase B — Interatividade Avançada e Histórico
- SQLite + SQLAlchemy para histórico persistente
- Histórico paginado com ordenação
- Ferramentas Cytoscape: zoom, export PNG, layouts
- Filtro inteligente de arestas (foco em anomalias)

### ✅ Fase C — Comparação, Exportação e Analytics
- Painel Chart.js com gráficos dinâmicos
- Exportação CSV e XLSX
- Modo Diff Side-by-Side com pan/zoom sincronizado
- Delta Metrics e renderização seletiva O(n)

### 🔮 Próximos Passos (Roadmap)

| Item | Descrição | Status |
|------|-----------|:------:|
| 🌐 **CI/CD Integration** | GitHub Action nativa em Docker para analisar PRs | ✅ Concluído |
| ☕ **Multi-Linguagem** | Suporte a Java, TypeScript e Go | ✅ Concluído |
| ⚡ **Otimização GPU** | Aceleração CUDA para inferência em lote | ✅ Concluído |
| 📱 **Notificações** | Alertas por e-mail/Slack via webhook | ✅ Concluído |
| 🧩 **Plugin VS Code** | Extensão para análise em tempo real no editor | ✅ Concluído |
| 🗂️ **Dashboard Multi-Projeto** | Projetos, scans, findings, ingestão JSON/SARIF e auth opt-in (Fase 3.3 MVP) | ✅ Concluído |
| ⚡ **ONNX Runtime** | Backend integrado: FP32 padrão (`--backend onnx`) e QInt8 via `--quantize` | ✅ Concluído |

---

## 🛠️ Stack Tecnológica

| Categoria | Tecnologias |
|-----------|-------------|
| **Linguagem** | ![Python](https://img.shields.io/badge/Python_3.10+-4f46e5?logo=python) |
| **ML / NLP** | ![Hugging Face](https://img.shields.io/badge/🤗_Transformers-10b981) ![PyTorch](https://img.shields.io/badge/PyTorch-ef4444?logo=pytorch) ![CodeBERT](https://img.shields.io/badge/CodeBERT_Microsoft-059669) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005ced?logo=onnx) |
| **Parser Estrutural** | ![Tree-sitter](https://img.shields.io/badge/Tree--sitter_(C_Native)-f59e0b) |
| **Backend** | ![FastAPI](https://img.shields.io/badge/FastAPI_(Assíncrono)-059669?logo=fastapi) ![Uvicorn](https://img.shields.io/badge/Uvicorn-4f46e5) |
| **Grafos** | ![NetworkX](https://img.shields.io/badge/NetworkX-2563eb) ![Cytoscape.js](https://img.shields.io/badge/Cytoscape.js-facc15) |
| **Banco de Dados** | ![SQLite](https://img.shields.io/badge/SQLite-0ea5e9?logo=sqlite) ![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-ef4444) |
| **Dashboard** | ![CodeMirror 6](https://img.shields.io/badge/CodeMirror_6-1e293b) ![Chart.js](https://img.shields.io/badge/Chart.js-ff6384) |
| **Infraestrutura** | ![Docker](https://img.shields.io/badge/Docker-2496ed?logo=docker) |
| **Estatística** | ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy) |

### Dependências (`requirements.txt`)

```
# Core ML / NLP
transformers>=4.40.0
torch>=2.2.0
onnxruntime>=1.17.0
onnx>=1.15.0

# Parser Sintático
tree-sitter>=0.21.0
tree-sitter-python>=0.21.0
tree-sitter-language-pack>=1.8.0

# Computação Científica
numpy>=1.24.0
networkx>=3.0
psutil>=5.9.0

# Backend & API
fastapi>=0.100.0
uvicorn>=0.23.0
sqlalchemy>=2.0.0
slowapi>=0.1.8
sse-starlette>=1.6.1

# Exportação
openpyxl>=3.1.0
```

---

## 📣 Notificações (Slack / E-mail)

Configure as variáveis de ambiente e use `--notify` na CLI:

```bash
# Slack
export SADA_SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..."

# E-mail (SMTP)
export SADA_SMTP_HOST="smtp.exemplo.com"
export SADA_SMTP_PORT="587"
export SADA_SMTP_USER="usuario"
export SADA_SMTP_PASS="senha"
export SADA_SMTP_TO="destinatario@exemplo.com"

python cli.py ./src --recursive --notify
```

## 🧩 Plugin VS Code

A extensão em `vscode-extension/` executa a CLI SADA no arquivo ativo. Suporta todas as extensões da CLI (`.py`, `.java`, `.ts`, `.tsx`, `.js`, `.jsx`, `.go`, `.rs`, `.cs`, `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hh`).

**Configuração (`settings.json`):**

```json
{
  "sada.cliPath": "/caminho/para/sada/cli.py",
  "sada.pythonPath": "python",
  "sada.backend": "onnx"
}
```

- `sada.cliPath`: caminho absoluto para `cli.py`. Se vazio, resolve relativo ao diretório da extensão ou usa `SADA_CLI_PATH`.
- `sada.pythonPath`: interpretador Python (padrão `python`). Também aceita `SADA_PYTHON`.
- `sada.backend`: backend de inferência (`pytorch` ou `onnx`). Se vazio, usa `SADA_BACKEND` ou o padrão `pytorch`.
- As variáveis `SADA_MODEL`, `SADA_QUANTIZE` e `SADA_BACKEND` são repassadas automaticamente.

A versão atual é `1.0.2` (release com `.vsix` anexado em https://github.com/Churinti/sada/releases/tag/v1.0.2).

## ⚡ GPU / CUDA

A inferência usa CUDA automaticamente quando disponível (`torch.cuda.is_available()`). Para forçar CPU, instancie `AnalisadorSemanticoAdaptativo(use_gpu=False)`. O método `executar_lote` processa múltiplos arquivos em uma única passagem do modelo.

## ⚡ Backend ONNX (Fase 4)

O backend ONNX Runtime é opcional e fica isolado do PyTorch:

```bash
python cli.py arquivo.py --backend onnx              # ONNX FP32 (paridade com PyTorch)
python cli.py arquivo.py --backend onnx --quantize   # ONNX QInt8 (opt-in)
SADA_BACKEND=onnx python cli.py arquivo.py           # equivalente via env
```

- **`--backend onnx`** usa ONNX FP32 por padrão: 0 diferença de alertas contra o PyTorch na mesma máquina.
- **`--backend onnx --quantize`** usa QInt8 dinâmico: mais rápido e modelo de ~113 MB, com pequeno drift numérico.
- O modelo ONNX fica em `.cache/onnx/<model_id>/model.onnx` (ou `model_qint8.onnx`). Se não existir, o SADA exporta sob demanda e descarta o modelo PyTorch da memória.
- O cache semântico isola `backend` e `quantized` na chave SHA-256.
- Em CPU, a sessão ONNX usa arena de memória desligada e processa o lote em micro-lotes de 4 arquivos (`SADA_ONNX_BATCH_SIZE` ajusta o tamanho; `0` desliga).
- O backend ONNX roda em CPU.

## 🌐 CI/CD

Workflow em `.github/workflows/sada.yml` constrói a imagem Docker e analisa PRs, publicando um comentário com o resumo de alertas.

---

## 💚 Apoie o projeto

O SADA é gratuito, sem anúncios e sem paywall. Se ele ajudou no seu trabalho ou
estudo, você pode apoiar o projeto via **Pix** ou **Buy Me a Coffee**.

- **Pix:** chave aleatória `319c34c1-f659-443c-ad41-753acc89dafb` (titular: Paul Gonçalves)
- **Buy Me a Coffee:** [buymeacoffee.com/cervejahulc](https://buymeacoffee.com/cervejahulc)

O apoio é **voluntário** e **não compra** prioridade, consultoria, suporte nem
influência nos resultados. A licença continua MIT. Os valores ajudam a pagar
computação para benchmarks e inferências ONNX, testes em outras máquinas,
manutenção, CI e documentação.

Detalhes, titularidade da chave e o que o apoio não compra: [`docs/SUPPORT.md`](docs/SUPPORT.md).

---

## 📄 Licença

```
MIT License

Copyright (c) 2026 SADA Project

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

<div align="center">

**SADA** foi concebido sob a filosofia de que ferramentas de auditoria e segurança de alta fidelidade devem ser **descentralizadas, locais e acessíveis** a qualquer desenvolvedor, sem amarras corporativas ou dependência de APIs centralizadas de Big Techs.

<br>

[![MIT License](https://img.shields.io/badge/Licença-MIT-a5b4fc?style=for-the-badge)](#-licença)
[![Open Source](https://img.shields.io/badge/Open_Source-❤️-ef4444?style=for-the-badge)]()

<br>

*Compilado 100% para execução local. Distribuído sob Licença MIT.*

</div>

