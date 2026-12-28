import os
import ast
import json
import secrets
import hashlib
import time
import uuid
import re
import logging
import asyncio
import io
import csv
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from asyncio import Semaphore
from typing import Optional, List

import psutil
from fastapi import FastAPI, HTTPException, UploadFile, File, Request, BackgroundTasks, Depends, Query
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

# Dependências de Banco de Dados e Limitação de Taxa
from sqlalchemy import func
from sqlalchemy.orm import Session
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from dashboard.database.schema import (
    AnalysisHistory, get_db, Project, Scan, Finding, User, ProjectMember,
    hash_password, verify_password, hash_token, generate_api_token,
)
from dashboard.projects_router import router as projects_router

# ---------------------------------------------------------------------------
# Configuração de ambiente (multi-projeto / auth opt-in)
# ---------------------------------------------------------------------------
SADA_AUTH_REQUIRED = os.environ.get('SADA_AUTH_REQUIRED', '0') == '1'
SADA_DASHBOARD_ONLY = os.environ.get('SADA_DASHBOARD_ONLY', '0') == '1'

# Sessões em memória (MVP): token -> user_id
_SESSIONS: dict = {}


def _auth_enabled() -> bool:
    return SADA_AUTH_REQUIRED


def _get_session_user(request: Request, db) -> Optional[User]:
    if not _auth_enabled():
        return None
    token = request.cookies.get('sada_session')
    if not token or token not in _SESSIONS:
        return None
    uid = _SESSIONS[token]
    return db.query(User).filter(User.id == uid).first()


def _require_user(request: Request, db) -> Optional[User]:
    """Retorna User se auth ativo, None se inativo. Levanta 401 se ativo e sem sessão."""
    if not _auth_enabled():
        return None
    user = _get_session_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail='Autenticação necessária.')
    return user


def _check_project_access(project: Project, user: Optional[User], db) -> None:
    """Verifica se o usuário tem acesso ao projeto (quando auth ativo)."""
    if not _auth_enabled() or user is None:
        return
    if user.role == 'admin':
        return
    member = db.query(ProjectMember).filter(
        ProjectMember.project_id == project.id,
        ProjectMember.user_id == user.id,
    ).first()
    if member is None:
        raise HTTPException(status_code=403, detail='Acesso negado ao projeto.')


def _verify_ci_token(project: Project, request: Request) -> bool:
    """Verifica token de CI (header X-SADA-Token) contra hash do projeto."""
    if not project.api_token_hash:
        return False
    token = request.headers.get('X-SADA-Token', '')
    if not token:
        return False
    return secrets.compare_digest(hash_token(token), project.api_token_hash)

# openpyxl para exportação XLSX
try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    logging.warning("openpyxl nao disponivel — exportacao XLSX desabilitada. Instale com: pip install openpyxl")

# ---------------------------------------------------------------------------
# Configuração de Logging e Limitação de Taxa
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sada.dashboard")

limiter = Limiter(key_func=get_remote_address)

# ---------------------------------------------------------------------------
# Aplicação FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="SADA — Dashboard de Engenharia Semântica",
    description="Portal de análise e auditoria de dependências semânticas em código Python via CodeBERT.",
    version="2.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Multi-projeto (Fase 3.3)
app.include_router(projects_router)

# ---------------------------------------------------------------------------
# Diretórios
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
EXPORTS_DIR = os.path.join(PROJECT_DIR, "exports")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
IMG_DIR = os.path.join(PROJECT_DIR, "img")

os.makedirs(EXPORTS_DIR, exist_ok=True)

templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ---------------------------------------------------------------------------
# Controle de Concorrência e Estado
# ---------------------------------------------------------------------------
# Limita a 3 análises simultâneas para evitar OOM com o modelo CodeBERT
analysis_semaphore = Semaphore(3)

# Armazena estado das análises em memória (analysis_id → state dict)
analyses_store: dict = {}

# Pool de threads para executar a inferência CodeBERT sem bloquear o event loop
executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="sada-worker")

# ---------------------------------------------------------------------------
# Constantes de Segurança
# ---------------------------------------------------------------------------
MAX_CODE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB

DANGEROUS_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "requests",
    "urllib", "http", "ftplib", "smtplib", "ctypes", "mmap",
    "importlib", "builtins", "signal", "threading", "multiprocessing",
}

# ---------------------------------------------------------------------------
# Modelos de Request
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    codigo: str
    pooling: str = "entropy"
    arquivo_nome: Optional[str] = "live_analysis.py"


# ---------------------------------------------------------------------------
# Middleware — Monitoramento de Performance
# ---------------------------------------------------------------------------
@app.middleware("http")
async def monitor_performance(request: Request, call_next):
    start = time.time()
    try:
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024
    except Exception:
        mem_before = 0.0

    response = await call_next(request)

    duration_ms = (time.time() - start) * 1000
    try:
        mem_after = psutil.Process().memory_info().rss / 1024 / 1024
        delta_mem = mem_after - mem_before
    except Exception:
        delta_mem = 0.0

    logger.info(
        "[PERF] %s %s | %.0fms | Δmem: %.1fMB",
        request.method, request.url.path, duration_ms, delta_mem,
    )

    if duration_ms > 30_000:
        logger.warning("[SLOW] Requisição demorou %.1fs — avaliar otimização.", duration_ms / 1000)

    response.headers["X-Process-Time"] = f"{duration_ms:.0f}ms"
    return response


# ---------------------------------------------------------------------------
# Utilitários de Segurança e Validação
# ---------------------------------------------------------------------------
def validate_uuid(uuid_string: str) -> str:
    """Valida o formato do UUID de forma estrita para evitar injeção ou parâmetros maliciosos."""
    uuid_pattern = re.compile(
        r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        re.IGNORECASE
    )
    if not uuid_pattern.match(uuid_string):
        raise HTTPException(
            status_code=400,
            detail="ID inválido. Utilize um formato UUID v4 válido."
        )
    return uuid_string


def validar_codigo_python(codigo: str) -> None:
    """
    Valida o código Python enviado pelo usuário:
    1. Tamanho máximo (5MB)
    2. Sintaxe Python válida (via ast.parse — sem execução)
    3. Ausência de imports de módulos perigosos
    """
    if len(codigo.encode("utf-8")) > MAX_CODE_BYTES:
        raise HTTPException(status_code=413, detail="Código muito grande. Limite: 5MB.")

    try:
        tree = ast.parse(codigo)
    except SyntaxError as e:
        raise HTTPException(status_code=400, detail=f"Código Python inválido: {e.msg} (linha {e.lineno})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modulo_raiz = alias.name.split(".")[0]
                if modulo_raiz in DANGEROUS_IMPORTS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Import '{modulo_raiz}' não permitido para análise estática de segurança."
                    )
        elif isinstance(node, ast.ImportFrom):
            modulo_raiz = (node.module or "").split(".")[0]
            if modulo_raiz in DANGEROUS_IMPORTS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Import '{modulo_raiz}' não permitido para análise estática de segurança."
                )


def cleanup_old_analyses(max_age_seconds: int = 3600) -> None:
    """Remove análises completadas ou com erro há mais de max_age_seconds."""
    agora = time.time()
    ids_expirados = [
        aid for aid, estado in analyses_store.items()
        if estado.get("status") in ("completed", "error")
        and (agora - estado.get("completed_at", agora)) > max_age_seconds
    ]
    for aid in ids_expirados:
        del analyses_store[aid]
    if ids_expirados:
        logger.info("[CLEANUP] %d análise(s) antigas removidas da memória.", len(ids_expirados))


# ---------------------------------------------------------------------------
# Runner de Análise (executa em thread separada)
# ---------------------------------------------------------------------------
SADA_DASHBOARD_ONLY = os.environ.get('SADA_DASHBOARD_ONLY', '0') == '1'


def _executar_analise_sync(analysis_id: str, codigo: str, pooling: str, arquivo_nome: str) -> None:
    if SADA_DASHBOARD_ONLY:
        analyses_store[analysis_id].update({
            'status': 'error', 'progress': 0,
            'message': 'Análise ao vivo desativada (SADA_DASHBOARD_ONLY=1). Use ingestão de scans.',
            'step': 'error', 'completed_at': time.time(),
        })
        return
    """
    Executa o pipeline SADA completo em thread dedicada.
    Atualiza analyses_store com progresso e resultado final.
    NUNCA executa o código do usuário — apenas análise estática semântica.
    """
    def _atualizar(progress: int, message: str, step: str):
        analyses_store[analysis_id].update({
            "progress": progress,
            "message": message,
            "step": step,
        })

    start_time = time.time()
    try:
        _atualizar(10, "Carregando pipeline SADA...", "loading")

        # Import lazy para não bloquear o startup do servidor
        from core import AnalisadorSemanticoAdaptativo
        from core.ast_mapping import ASTMapping

        linguagem = ASTMapping.detectar_por_extensao(arquivo_nome or "live_analysis.py")

        _atualizar(20, f"Tokenizando código ({linguagem})...", "tokenizing")
        time.sleep(0.3)  # Feedback visual mínimo

        analisador = AnalisadorSemanticoAdaptativo(language=linguagem)

        _atualizar(45, "Inferindo embeddings com CodeBERT (pode levar alguns segundos)...", "inference")

        resultado = analisador.executar_pipeline(
            codigo,
            arquivo_alvo=arquivo_nome,
            pooling_method=pooling,
            language=linguagem,
        )

        _atualizar(85, "Construindo grafo semântico e calculando métricas...", "building_graph")
        time.sleep(0.2)

        # Salva relatório no diretório exports automaticamente
        safe_name = re.sub(r"[^\w\-.]", "_", arquivo_nome)
        export_filename = f"live_{safe_name}_{int(time.time())}.json"
        export_path = os.path.join(EXPORTS_DIR, export_filename)
        with open(export_path, "w", encoding="utf-8") as f:
            json.dump(resultado, f, ensure_ascii=False, indent=2)

        processing_time = int((time.time() - start_time) * 1000)

        # Persistência estruturada automática no SQLite
        from dashboard.database.schema import SessionLocal
        db = SessionLocal()
        try:
            history_entry = AnalysisHistory(
                id=analysis_id,
                filename=arquivo_nome or "live_analysis.py",
                pooling_method=pooling,
                threshold=float(resultado.get("threshold_dinamico", 0.01)),
                num_nodes=int(resultado["metricas_adicionais"].get("num_nos", 0)),
                num_edges=int(resultado["metricas_adicionais"].get("num_arestas", 0)),
                density=float(resultado["metricas_adicionais"].get("densidade", 0.0)),
                alert_count=len(resultado.get("alertas", [])),
                processing_time_ms=processing_time,
                json_path=f"exports/{export_filename}"
            )
            db.add(history_entry)
            db.commit()
            logger.info("[SQLITE] Análise persistida com sucesso no histórico: %s", analysis_id[:8])
        except Exception as sqle:
            logger.warning("[SQLITE] Falha ao persistir histórico: %s", sqle)
            db.rollback()
        finally:
            db.close()

        analyses_store[analysis_id].update({
            "status": "completed",
            "progress": 100,
            "message": "Análise concluída com sucesso!",
            "step": "completed",
            "result": resultado,
            "export_filename": export_filename,
            "completed_at": time.time(),
        })

        logger.info(
            "[ANÁLISE] %s concluída | %d nós | %d alertas | exportada como %s",
            analysis_id[:8], len(resultado["grafo"]["nos"]),
            len(resultado["alertas"]), export_filename,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("[ERRO] Análise %s falhou: %s", analysis_id[:8], e, exc_info=True)
        analyses_store[analysis_id].update({
            "status": "error",
            "progress": 0,
            "message": f"Erro durante análise: {str(e)}",
            "step": "error",
            "error": str(e),
            "completed_at": time.time(),
        })


# ---------------------------------------------------------------------------
# Endpoints — Análise ao Vivo
# ---------------------------------------------------------------------------

@app.post("/api/analyze", summary="Submete código para análise semântica assíncrona")
async def analyze_code(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Valida o código, inicia a análise em background e retorna um ID de rastreamento.
    O progresso pode ser acompanhado via SSE em /api/analyze/{id}/stream.
    """
    if (request.arquivo_nome or "").lower().endswith(".py"):
        validar_codigo_python(request.codigo)
    cleanup_old_analyses()

    analysis_id = str(uuid.uuid4())
    analyses_store[analysis_id] = {
        "status": "processing",
        "progress": 0,
        "message": "Iniciando análise...",
        "step": "queued",
        "started_at": time.time(),
    }

    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        executor,
        _executar_analise_sync,
        analysis_id,
        request.codigo,
        request.pooling,
        request.arquivo_nome or "live_analysis.py",
    )

    logger.info("[ANÁLISE] Nova análise iniciada: %s (pooling=%s)", analysis_id[:8], request.pooling)

    return {
        "analysis_id": analysis_id,
        "status": "processing",
        "stream_url": f"/api/analyze/{analysis_id}/stream",
        "status_url": f"/api/analyze/{analysis_id}",
    }


@app.get("/api/analyze/{analysis_id}/stream", summary="Stream SSE de progresso da análise")
async def stream_analysis_progress(analysis_id: str, request: Request):
    """
    Server-Sent Events: emite eventos de progresso a cada 500ms.
    Eventos: progress | complete | error
    """
    async def event_generator():
        if analysis_id not in analyses_store:
            yield {
                "event": "error",
                "data": json.dumps({"error": "ID de análise não encontrado."}),
            }
            return

        while True:
            if await request.is_disconnected():
                logger.info("[SSE] Cliente desconectou: %s", analysis_id[:8])
                break

            estado = analyses_store.get(analysis_id, {})
            status = estado.get("status", "processing")

            if status == "completed":
                # Envia progresso final antes de completar
                yield {
                    "event": "progress",
                    "data": json.dumps({
                        "progress": 100,
                        "message": "Concluído!",
                        "step": "completed",
                    }),
                }
                yield {
                    "event": "complete",
                    "data": json.dumps({
                        "result": estado.get("result", {}),
                        "export_filename": estado.get("export_filename", ""),
                    }),
                }
                break

            elif status == "error":
                yield {
                    "event": "error",
                    "data": json.dumps({"error": estado.get("error", "Erro desconhecido.")}),
                }
                break

            else:
                yield {
                    "event": "progress",
                    "data": json.dumps({
                        "progress": estado.get("progress", 0),
                        "message": estado.get("message", "Processando..."),
                        "step": estado.get("step", "processing"),
                    }),
                }

            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.get("/api/analyze/{analysis_id}", summary="Status atual de uma análise")
async def get_analysis_status(analysis_id: str):
    """Polling alternativo ao SSE — retorna estado atual da análise."""
    if analysis_id not in analyses_store:
        raise HTTPException(status_code=404, detail="Análise não encontrada.")
    estado = analyses_store[analysis_id]
    # Não inclui o resultado completo no polling de status (apenas metadados)
    return {
        "status": estado.get("status"),
        "progress": estado.get("progress"),
        "message": estado.get("message"),
        "step": estado.get("step"),
        "export_filename": estado.get("export_filename"),
    }


@app.post("/api/upload", summary="Upload de arquivo .py para análise")
async def upload_python_file(file: UploadFile = File(...)):
    """
    Recebe um arquivo .py, valida extensão, tamanho e sintaxe.
    Retorna o conteúdo como string para ser carregado no editor.
    """
    EXTENSOES_DASH = (".py", ".java", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".cs", ".cpp", ".cc", ".cxx", ".hpp", ".hh")
    if not (file.filename or "").lower().endswith(EXTENSOES_DASH):
        raise HTTPException(status_code=400, detail="Extensão não suportada. Use: .py, .java, .ts, .tsx, .js, .jsx, .go, .rs, .cs, .cpp, .cc, .cxx, .hpp, .hh")

    conteudo = await file.read()

    if len(conteudo) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Arquivo muito grande. Limite: 5MB.")

    try:
        codigo = conteudo.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Arquivo deve estar codificado em UTF-8.")

    # Validação de sintaxe e segurança (sem execução) — apenas para Python
    if (file.filename or "").lower().endswith(".py"):
        validar_codigo_python(codigo)

    return {
        "filename": file.filename,
        "codigo": codigo,
        "linhas": codigo.count("\n") + 1,
        "bytes": len(conteudo),
    }


# ---------------------------------------------------------------------------
# Endpoints — Histórico Persistente SQLite (FASE B)
# ---------------------------------------------------------------------------

@app.get("/api/history", summary="Retorna histórico paginado e seguro de análises")
@limiter.limit("30/minute")
async def get_history(
    request: Request,
    page: int = Query(1, ge=1, le=1000),
    per_page: int = Query(20, ge=1, le=100),
    sort_by: str = Query("created_at", pattern="^(created_at|filename|alert_count|f1_score|num_nodes)$"),
    order: str = Query("desc", pattern="^(asc|desc)$"),
    search: Optional[str] = Query(None, max_length=255),
    db: Session = Depends(get_db)
):
    # Sanitização contra injeções SQL
    if search:
        search = search.strip()
        search = re.sub(r'[^\w\s\-\.]', '', search)

    query = db.query(AnalysisHistory)

    if search:
        query = query.filter(AnalysisHistory.filename.ilike(f'%{search}%'))

    order_column = getattr(AnalysisHistory, sort_by)
    if order == "desc":
        query = query.order_by(order_column.desc())
    else:
        query = query.order_by(order_column.asc())

    total = query.count()

    if total > 10000:
        raise HTTPException(status_code=400, detail="Muitos resultados encontrados. Refine sua busca.")

    offset = (page - 1) * per_page
    items = query.offset(offset).limit(per_page).all()

    return {
        'items': [item.to_dict() for item in items],
        'pagination': {
            'page': page,
            'per_page': per_page,
            'total': total,
            'pages': (total + per_page - 1) // per_page
        }
    }


@app.get("/api/history/stats/summary", summary="Retorna sumário estatístico global das análises")
@limiter.limit("30/minute")
async def get_history_stats(
    request: Request,
    db: Session = Depends(get_db)
):
    """IMPORTANTE: Esta rota DEVE ficar antes de /api/history/{analysis_id}.
    No FastAPI, rotas estáticas têm prioridade sobre rotas com parâmetro dinâmico
    apenas se registradas primeiro.
    """
    stats = db.query(
        func.count(AnalysisHistory.id).label('total_analyses'),
        func.avg(AnalysisHistory.alert_count).label('avg_alerts'),
        func.avg(AnalysisHistory.f1_score).label('avg_f1'),
        func.max(AnalysisHistory.alert_count).label('max_alerts'),
        func.min(AnalysisHistory.created_at).label('first_analysis'),
        func.max(AnalysisHistory.created_at).label('last_analysis')
    ).first()

    return {
        'total_analyses': stats.total_analyses or 0,
        'avg_alerts': round(stats.avg_alerts, 2) if stats.avg_alerts else 0,
        'avg_f1_score': round(stats.avg_f1, 4) if stats.avg_f1 else None,
        'max_alerts': stats.max_alerts or 0,
        'first_analysis': stats.first_analysis.isoformat() if stats.first_analysis else None,
        'last_analysis': stats.last_analysis.isoformat() if stats.last_analysis else None
    }


@app.get("/api/history/{analysis_id}", summary="Retorna relatório detalhado do histórico")
@limiter.limit("60/minute")
async def get_analysis_detail(
    request: Request,
    analysis_id: str,
    db: Session = Depends(get_db)
):
    analysis_id = validate_uuid(analysis_id)

    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Análise não encontrada.")

    # Proteção de registros órfãos: se JSON não existe mais no disco, remove do banco
    json_abs_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        analysis.json_path
    ) if not os.path.isabs(analysis.json_path) else analysis.json_path

    if not os.path.exists(json_abs_path):
        db.delete(analysis)
        db.commit()
        raise HTTPException(
            status_code=404,
            detail="Arquivo JSON não encontrado. O registro órfão correspondente foi higienizado do banco."
        )

    try:
        with open(json_abs_path, 'r', encoding='utf-8') as f:
            full_data = json.load(f)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Arquivo JSON corrompido.")

    return {
        **analysis.to_dict(),
        'full_report': full_data
    }


@app.delete("/api/history/{analysis_id}", summary="Exclui análise do histórico e remove arquivo físico")
@limiter.limit("10/minute")
async def delete_analysis(
    request: Request,
    analysis_id: str,
    db: Session = Depends(get_db)
):
    analysis_id = validate_uuid(analysis_id)

    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Análise não encontrada.")

    # Remove arquivo JSON fisicamente
    json_abs_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        analysis.json_path
    ) if not os.path.isabs(analysis.json_path) else analysis.json_path

    try:
        if os.path.exists(json_abs_path):
            os.remove(json_abs_path)
    except PermissionError:
        raise HTTPException(status_code=500, detail="Sem permissão do SO para deletar o arquivo físico.")
    except Exception as e:
        logger.warning("Erro ao remover arquivo físico: %s", e)

    db.delete(analysis)
    db.commit()

    return {
        'message': 'Análise excluída com sucesso.',
        'id': analysis_id
    }


# ---------------------------------------------------------------------------
# Utilitário de Carregamento Seguro de JSON (Fase C)
# ---------------------------------------------------------------------------

def _resolve_json_path(json_path: str) -> str:
    """Converte json_path relativo para caminho absoluto."""
    if os.path.isabs(json_path):
        return json_path
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        json_path
    )


def load_json_safe(path: str, max_nodes: int = 1000) -> dict:
    """
    Carrega JSON com validação de tamanho.
    Se grafo for muito grande, trunca para os nós mais importantes (por pagerank/grau).
    """
    abs_path = _resolve_json_path(path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Arquivo JSON não encontrado: {abs_path}")

    file_size = os.path.getsize(abs_path)
    if file_size > 50 * 1024 * 1024:  # 50 MB
        raise ValueError("Arquivo JSON muito grande (>50MB)")

    with open(abs_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Suporta ambos os formatos: {grafo: {nos, arestas}} e {elements: {nodes, edges}}
    # Formato SADA nativo: data["grafo"]["nos"] / data["grafo"]["arestas"]
    grafo = data.get("grafo", {})
    nos_raw = grafo.get("nos", [])
    arestas_raw = grafo.get("arestas", [])

    # Constrói elements no formato Cytoscape.js para reutilização no frontend
    nodes = [{"data": n} for n in nos_raw]
    edges = []
    for a in arestas_raw:
        edges.append({"data": {
            "id": f"{a.get('origem','')}-{a.get('destino','')}",
            "source": a.get("origem", ""),
            "target": a.get("destino", ""),
            "weight": a.get("peso", 0),
            "alert": a.get("alerta", False),
        }})

    if len(nodes) > max_nodes:
        # Ordena por grau (número de arestas conectadas) — proxy do PageRank
        node_ids = {n["data"].get("id", "") for n in nodes}
        degree = {nid: 0 for nid in node_ids}
        for e in edges:
            s = e["data"].get("source", "")
            t = e["data"].get("target", "")
            if s in degree:
                degree[s] += 1
            if t in degree:
                degree[t] += 1

        nodes_sorted = sorted(nodes, key=lambda n: degree.get(n["data"].get("id", ""), 0), reverse=True)
        top_nodes = nodes_sorted[:max_nodes]
        top_ids = {n["data"].get("id", "") for n in top_nodes}
        filtered_edges = [e for e in edges if e["data"]["source"] in top_ids and e["data"]["target"] in top_ids]

        data["_elements"] = {"nodes": top_nodes, "edges": filtered_edges}
        data["_truncated"] = True
        data["_original_node_count"] = len(nodes)
    else:
        data["_elements"] = {"nodes": nodes, "edges": edges}
        data["_truncated"] = False

    return data


# ---------------------------------------------------------------------------
# Endpoints — Analytics (Fase C)
# ---------------------------------------------------------------------------

@app.get("/api/analytics/timeline", summary="Serie temporal de metricas agregadas por dia")
@limiter.limit("30/minute")
async def get_analytics_timeline(
    request: Request,
    days: int = Query(30, ge=7, le=365),
    db: Session = Depends(get_db)
):
    """Retorna metricas diarias para Chart.js (line chart com dual axis)."""
    cutoff_date = datetime.utcnow() - timedelta(days=days)

    results = db.query(
        func.date(AnalysisHistory.created_at).label('date'),
        func.count(AnalysisHistory.id).label('count'),
        func.avg(AnalysisHistory.alert_count).label('avg_alerts'),
        func.avg(AnalysisHistory.num_nodes).label('avg_nodes'),
        func.avg(AnalysisHistory.density).label('avg_density')
    ).filter(
        AnalysisHistory.created_at >= cutoff_date
    ).group_by(
        func.date(AnalysisHistory.created_at)
    ).order_by(
        func.date(AnalysisHistory.created_at)
    ).all()

    labels = []
    for r in results:
        d = r.date
        if hasattr(d, 'strftime'):
            labels.append(d.strftime('%Y-%m-%d'))
        else:
            labels.append(str(d))

    return {
        'labels': labels,
        'analyses_per_day': [r.count for r in results],
        'alerts_per_day': [round(r.avg_alerts, 1) if r.avg_alerts else 0 for r in results],
        'nodes_per_day': [round(r.avg_nodes, 1) if r.avg_nodes else 0 for r in results],
        'density_per_day': [round(r.avg_density, 4) if r.avg_density else 0 for r in results],
    }


@app.get("/api/analytics/pooling-distribution", summary="Distribuicao de metodos de pooling")
@limiter.limit("30/minute")
async def get_pooling_distribution(
    request: Request,
    db: Session = Depends(get_db)
):
    """Retorna contagem por pooling_method para donut chart."""
    results = db.query(
        AnalysisHistory.pooling_method,
        func.count(AnalysisHistory.id).label('count')
    ).group_by(AnalysisHistory.pooling_method).all()

    return {
        'labels': [r.pooling_method or 'N/A' for r in results],
        'counts': [r.count for r in results],
    }


@app.get("/api/analytics/top-files", summary="Top-N arquivos mais analisados")
@limiter.limit("30/minute")
async def get_top_files(
    request: Request,
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    """Retorna arquivos com maior numero de analises e media de alertas."""
    results = db.query(
        AnalysisHistory.filename,
        func.count(AnalysisHistory.id).label('analysis_count'),
        func.avg(AnalysisHistory.alert_count).label('avg_alerts'),
        func.avg(AnalysisHistory.num_nodes).label('avg_nodes'),
        func.avg(AnalysisHistory.density).label('avg_density'),
    ).group_by(
        AnalysisHistory.filename
    ).order_by(
        func.count(AnalysisHistory.id).desc()
    ).limit(limit).all()

    return {
        'filenames': [r.filename for r in results],
        'analysis_counts': [r.analysis_count for r in results],
        'alert_counts': [round(r.avg_alerts, 1) if r.avg_alerts else 0 for r in results],
        'nodes_avg': [round(r.avg_nodes, 1) if r.avg_nodes else 0 for r in results],
        'density_avg': [round(r.avg_density, 4) if r.avg_density else 0 for r in results],
    }


# ---------------------------------------------------------------------------
# Endpoints — Exportacao (Fase C)
# ---------------------------------------------------------------------------

@app.get("/api/export/csv", summary="Exporta historico completo em CSV")
@limiter.limit("20/minute")
async def export_history_csv(
    request: Request,
    search: Optional[str] = Query(None, max_length=255),
    sort_by: str = Query("created_at", pattern="^(created_at|filename|alert_count|num_nodes|density)$"),
    order: str = Query("desc", pattern="^(asc|desc)$"),
    max_rows: int = Query(10000, le=50000),
    db: Session = Depends(get_db)
):
    """Exporta historico filtrado como CSV com Content-Disposition: attachment."""
    if search:
        search = re.sub(r'[^\w\s\-\.]', '', search.strip())

    query = db.query(AnalysisHistory)
    if search:
        query = query.filter(AnalysisHistory.filename.ilike(f'%{search}%'))

    order_column = getattr(AnalysisHistory, sort_by)
    query = query.order_by(order_column.desc() if order == "desc" else order_column.asc())
    items = query.limit(max_rows).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['id', 'filename', 'pooling_method', 'threshold', 'num_nodes',
                     'num_edges', 'density', 'alert_count', 'f1_score',
                     'processing_time_ms', 'created_at'])

    for a in items:
        writer.writerow([
            a.id, a.filename, a.pooling_method, a.threshold,
            a.num_nodes, a.num_edges, round(a.density, 6),
            a.alert_count, round(a.f1_score, 4) if a.f1_score else '',
            a.processing_time_ms,
            a.created_at.strftime('%Y-%m-%d %H:%M:%S') if a.created_at else '',
        ])

    output.seek(0)
    filename = f"sada_historico_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename={filename}'}
    )


@app.get("/api/export/xlsx", summary="Exporta historico completo em XLSX (2 abas)")
@limiter.limit("5/minute")
async def export_history_xlsx(
    request: Request,
    max_rows: int = Query(10000, le=50000),
    db: Session = Depends(get_db)
):
    """
    Exporta historico em XLSX com 2 abas:
    - Metricas: resumo de cada analise
    - Alertas: alertas individuais (reprocessa JSONs)
    Limitado a 5 requests/minuto por ser operacao custosa.
    """
    if not OPENPYXL_AVAILABLE:
        raise HTTPException(status_code=501, detail="openpyxl nao instalado. Execute: pip install openpyxl")

    analyses = db.query(AnalysisHistory).order_by(AnalysisHistory.created_at.desc()).limit(max_rows).all()

    wb = Workbook()

    # === ABA 1: METRICAS ===
    ws_metrics = wb.active
    ws_metrics.title = "Metricas"

    header_fill = PatternFill(start_color="6366f1", end_color="6366f1", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")

    headers_m = ['ID', 'Arquivo', 'Pooling', 'Threshold', 'Nos', 'Arestas',
                 'Densidade', 'Alertas', 'F1-Score', 'Tempo (ms)', 'Data']
    for col, h in enumerate(headers_m, 1):
        cell = ws_metrics.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')

    for ri, a in enumerate(analyses, 2):
        ws_metrics.cell(ri, 1, str(a.id))
        ws_metrics.cell(ri, 2, a.filename)
        ws_metrics.cell(ri, 3, a.pooling_method)
        ws_metrics.cell(ri, 4, a.threshold)
        ws_metrics.cell(ri, 5, a.num_nodes)
        ws_metrics.cell(ri, 6, a.num_edges)
        ws_metrics.cell(ri, 7, round(a.density, 6))
        ws_metrics.cell(ri, 8, a.alert_count)
        ws_metrics.cell(ri, 9, round(a.f1_score, 4) if a.f1_score else None)
        ws_metrics.cell(ri, 10, a.processing_time_ms)
        ws_metrics.cell(ri, 11, a.created_at.strftime('%Y-%m-%d %H:%M:%S') if a.created_at else '')

    for col in range(1, len(headers_m) + 1):
        ws_metrics.column_dimensions[get_column_letter(col)].width = 18

    # === ABA 2: ALERTAS ===
    ws_alerts = wb.create_sheet("Alertas")
    headers_a = ['Analise ID', 'Arquivo', 'Tipo', 'Mensagem', 'No Origem', 'No Destino', 'Peso']
    for col, h in enumerate(headers_a, 1):
        cell = ws_alerts.cell(row=1, column=col, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')

    MAX_ALERTS = 50000
    alert_row = 2
    alert_count = 0

    for a in analyses:
        if alert_count >= MAX_ALERTS:
            break
        try:
            abs_path = _resolve_json_path(a.json_path)
            if not os.path.exists(abs_path):
                continue
            with open(abs_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for alert in data.get('alertas', []):
                if alert_count >= MAX_ALERTS:
                    break
                ws_alerts.cell(alert_row, 1, str(a.id))
                ws_alerts.cell(alert_row, 2, a.filename)
                ws_alerts.cell(alert_row, 3, str(alert.get('tipo', alert.get('camada', 'N/A'))))
                ws_alerts.cell(alert_row, 4, str(alert.get('mensagem', 'N/A'))[:500])
                ws_alerts.cell(alert_row, 5, str(alert.get('origem', alert.get('no_origem', 'N/A'))))
                ws_alerts.cell(alert_row, 6, str(alert.get('destino', alert.get('no_destino', 'N/A'))))
                ws_alerts.cell(alert_row, 7, float(alert.get('peso_atencao', alert.get('peso', 0) or 0)))
                alert_row += 1
                alert_count += 1
        except Exception as e:
            logger.warning("Erro ao processar alertas de %s: %s", a.id[:8], e)
            continue

    for col in range(1, len(headers_a) + 1):
        ws_alerts.column_dimensions[get_column_letter(col)].width = 22

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    filename = f"sada_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    return StreamingResponse(
        output,
        media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        headers={'Content-Disposition': f'attachment; filename={filename}'}
    )


@app.get("/api/export/{analysis_id}/csv", summary="Exporta arestas do grafo de uma analise em CSV")
@limiter.limit("20/minute")
async def export_analysis_csv(
    request: Request,
    analysis_id: str,
    db: Session = Depends(get_db)
):
    """Exporta as arestas do grafo de uma analise especifica como CSV."""
    analysis_id = validate_uuid(analysis_id)
    analysis = db.query(AnalysisHistory).filter(AnalysisHistory.id == analysis_id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Analise nao encontrada.")

    abs_path = _resolve_json_path(analysis.json_path)
    if not os.path.exists(abs_path):
        raise HTTPException(status_code=404, detail="Arquivo JSON nao encontrado.")

    try:
        with open(abs_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        raise HTTPException(status_code=500, detail="Arquivo JSON corrompido.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['origem', 'destino', 'peso', 'alerta'])

    for aresta in data.get('grafo', {}).get('arestas', []):
        writer.writerow([
            aresta.get('origem', ''),
            aresta.get('destino', ''),
            aresta.get('peso', ''),
            aresta.get('alerta', False),
        ])

    output.seek(0)
    safe_name = re.sub(r'[^\w\-]', '_', analysis.filename)
    filename = f"sada_grafo_{safe_name}_{analysis_id[:8]}.csv"
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename={filename}'}
    )


# ---------------------------------------------------------------------------
# Endpoint — Comparacao de Analises (Fase C)
# ---------------------------------------------------------------------------

@app.get("/api/compare", summary="Compara duas analises e retorna diff estruturado")
@limiter.limit("10/minute")
async def compare_analyses(
    request: Request,
    id_a: str = Query(..., pattern="^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"),
    id_b: str = Query(..., pattern="^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"),
    include_graphs: bool = Query(True),
    max_nodes: int = Query(500, le=2000),
    db: Session = Depends(get_db)
):
    """
    Compara duas analises do historico.
    - include_graphs=False: retorna apenas metricas de delta (rapido)
    - include_graphs=True: carrega os grafos e calcula diff de nos/arestas/alertas
    - max_nodes: limita o tamanho dos grafos para evitar OOM
    Rate limit: 10/minuto (operacao custosa).
    """
    if id_a == id_b:
        raise HTTPException(status_code=400, detail="IDs devem ser diferentes para comparacao.")

    analysis_a = db.query(AnalysisHistory).filter(AnalysisHistory.id == id_a).first()
    analysis_b = db.query(AnalysisHistory).filter(AnalysisHistory.id == id_b).first()

    if not analysis_a:
        raise HTTPException(status_code=404, detail=f"Analise A ({id_a[:8]}) nao encontrada.")
    if not analysis_b:
        raise HTTPException(status_code=404, detail=f"Analise B ({id_b[:8]}) nao encontrada.")

    # Delta de metricas (sem carregar JSONs — rapido)
    metric_delta = {
        'alert_count': (analysis_b.alert_count or 0) - (analysis_a.alert_count or 0),
        'num_nodes': (analysis_b.num_nodes or 0) - (analysis_a.num_nodes or 0),
        'num_edges': (analysis_b.num_edges or 0) - (analysis_a.num_edges or 0),
        'density': round(
            (analysis_b.density or 0.0) - (analysis_a.density or 0.0), 6
        ),
        'f1_score': round(
            (analysis_b.f1_score or 0.0) - (analysis_a.f1_score or 0.0), 4
        ) if analysis_a.f1_score and analysis_b.f1_score else None,
        'processing_time_ms': (analysis_b.processing_time_ms or 0) - (analysis_a.processing_time_ms or 0),
    }

    response = {
        'id_a': id_a,
        'id_b': id_b,
        'filename_a': analysis_a.filename,
        'filename_b': analysis_b.filename,
        'pooling_a': analysis_a.pooling_method,
        'pooling_b': analysis_b.pooling_method,
        'created_at_a': analysis_a.created_at.isoformat() if analysis_a.created_at else None,
        'created_at_b': analysis_b.created_at.isoformat() if analysis_b.created_at else None,
        'metrics_a': analysis_a.to_dict(),
        'metrics_b': analysis_b.to_dict(),
        'metric_delta': metric_delta,
    }

    if not include_graphs:
        return response

    # Carrega e converte grafos (com truncamento se necessario)
    try:
        data_a = load_json_safe(analysis_a.json_path, max_nodes)
        data_b = load_json_safe(analysis_b.json_path, max_nodes)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=413, detail=str(e))
    except Exception as e:
        logger.error("Erro ao carregar JSONs para comparacao: %s", e)
        raise HTTPException(status_code=500, detail=f"Erro ao carregar dados: {e}")

    elements_a = data_a.get("_elements", {"nodes": [], "edges": []})
    elements_b = data_b.get("_elements", {"nodes": [], "edges": []})

    # Conjuntos de IDs para calcular diff
    node_ids_a = {n["data"].get("id", "") for n in elements_a["nodes"]}
    node_ids_b = {n["data"].get("id", "") for n in elements_b["nodes"]}

    edge_keys_a = {(e["data"]["source"], e["data"]["target"]) for e in elements_a["edges"]}
    edge_keys_b = {(e["data"]["source"], e["data"]["target"]) for e in elements_b["edges"]}

    # Diff de alertas (baseado em (origem, destino, tipo))
    def alert_key(a_dict):
        return (
            str(a_dict.get('tipo', a_dict.get('camada', ''))),
            a_dict.get('origem', a_dict.get('no_origem', '')),
            a_dict.get('destino', a_dict.get('no_destino', '')),
        )

    alerts_a_raw = data_a.get('alertas', [])
    alerts_b_raw = data_b.get('alertas', [])
    alert_keys_a = {alert_key(a) for a in alerts_a_raw}
    alert_keys_b = {alert_key(a) for a in alerts_b_raw}

    alerts_new = [a for a in alerts_b_raw if alert_key(a) not in alert_keys_a][:100]
    alerts_fixed = [a for a in alerts_a_raw if alert_key(a) not in alert_keys_b][:100]

    response.update({
        'analysis_a': {
            'elements': elements_a,
            'truncated': data_a.get('_truncated', False),
            'original_node_count': data_a.get('_original_node_count', len(elements_a["nodes"])),
        },
        'analysis_b': {
            'elements': elements_b,
            'truncated': data_b.get('_truncated', False),
            'original_node_count': data_b.get('_original_node_count', len(elements_b["nodes"])),
        },
        'diff': {
            'nodes_added': list(node_ids_b - node_ids_a),
            'nodes_removed': list(node_ids_a - node_ids_b),
            'nodes_common': list(node_ids_a & node_ids_b),
            'edges_added': [{'source': s, 'target': t} for s, t in (edge_keys_b - edge_keys_a)],
            'edges_removed': [{'source': s, 'target': t} for s, t in (edge_keys_a - edge_keys_b)],
            'alerts_new': alerts_new,
            'alerts_fixed': alerts_fixed,
        },
    })

    return response


# ---------------------------------------------------------------------------
# Endpoints — Relatórios Salvos (legado, mantidos)
# ---------------------------------------------------------------------------

@app.get("/api/reports", summary="Lista relatórios JSON disponíveis em exports/")
async def list_reports():
    if not os.path.exists(EXPORTS_DIR):
        return []
    arquivos = sorted(f for f in os.listdir(EXPORTS_DIR) if f.endswith(".json"))
    return arquivos


@app.get("/api/reports/{filename}", summary="Retorna conteúdo de um relatório salvo")
async def get_report(filename: str):
    # Sanitiza para evitar path traversal
    safe_filename = os.path.basename(filename)
    filepath = os.path.join(EXPORTS_DIR, safe_filename)

    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Relatório não encontrado.")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao decodificar JSON: {e}")


# ---------------------------------------------------------------------------
# Rota Principal — SPA
# ---------------------------------------------------------------------------

@app.get("/favicon.ico", include_in_schema=False)
async def favicon_ico():
    return FileResponse(os.path.join(IMG_DIR, "favicon.ico"), media_type="image/x-icon")


@app.get("/favicon.png", include_in_schema=False)
async def favicon_png():
    return FileResponse(os.path.join(IMG_DIR, "favicon.png"), media_type="image/png")


@app.get("/", response_class=HTMLResponse, summary="Dashboard SADA")
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")

