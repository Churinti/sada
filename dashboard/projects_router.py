import os
import json
import secrets
import hashlib
from datetime import datetime, timedelta
from typing import Optional, List, Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Query, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from dashboard.database.schema import (
    get_db, Project, Scan, Finding, User, ProjectMember,
    hash_password, verify_password, hash_token, generate_api_token,
)
from dashboard.auth import (
    auth_enabled as _auth_enabled,
    get_session_user as _get_session_user,
    require_user as _require_user,
    create_session,
    delete_session,
    set_session_cookie,
)

router = APIRouter(prefix="/api", tags=["projects"])

SADA_DASHBOARD_ONLY = os.environ.get('SADA_DASHBOARD_ONLY', '0') == '1'

MAX_SCAN_PAYLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_FINDINGS_PER_SCAN = 20000
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPORTS_DIR = os.path.join(PROJECT_DIR, 'exports')


def _check_project_access(project: Project, user: Optional[User], db: Session) -> None:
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
    if not project.api_token_hash:
        return False
    token = request.headers.get('X-SADA-Token', '')
    if not token:
        return False
    return secrets.compare_digest(hash_token(token), project.api_token_hash)


def _slugify(name: str) -> str:
    import re
    s = (name or '').strip().lower()
    s = re.sub(r'[^a-z0-9]+', '-', s)
    s = s.strip('-')
    return s or 'projeto'


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class ProjectCreate(BaseModel):
    name: str
    slug: Optional[str] = None
    repo_url: Optional[str] = None
    gate_default: Optional[int] = 0


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    repo_url: Optional[str] = None
    gate_default: Optional[int] = None


class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str


class ScanIngest(BaseModel):
    project_slug: Optional[str] = None
    project_id: Optional[str] = None
    branch: Optional[str] = None
    commit_sha: Optional[str] = None
    source: Optional[str] = 'upload'
    model: Optional[str] = None
    quantized: Optional[str] = None
    # Either a SADA JSON report or a SARIF-like dict
    report: Optional[dict] = None


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------
@router.post('/auth/register', summary='Registra usuário (quando auth ativo)')
async def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if not _auth_enabled():
        raise HTTPException(status_code=400, detail='Auth desativado (SADA_AUTH_REQUIRED=0).')
    username = (req.username or '').strip()
    if not 3 <= len(username) <= 64 or any(c.isspace() for c in username):
        raise HTTPException(status_code=400, detail='Usuário inválido: 3 a 64 caracteres, sem espaços.')
    if len(req.password or '') < 8:
        raise HTTPException(status_code=400, detail='Senha muito curta: mínimo de 8 caracteres.')
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=409, detail='Usuário já existe.')
    # primeiro usuário vira admin; os demais entram sempre como viewer
    role = 'admin' if db.query(User).count() == 0 else 'viewer'
    user = User(username=username, password_hash=hash_password(req.password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user.to_dict()


@router.post('/auth/login', summary='Login')
async def login(req: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    if not _auth_enabled():
        raise HTTPException(status_code=400, detail='Auth desativado.')
    user = db.query(User).filter(User.username == req.username).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail='Credenciais inválidas.')
    token = create_session(user.id)
    set_session_cookie(response, request, token)
    return {'status': 'ok', 'user': user.to_dict()}


@router.post('/auth/logout', summary='Logout')
async def logout(request: Request, response: Response):
    delete_session(request)
    response.delete_cookie('sada_session')
    return {'status': 'ok'}


@router.get('/auth/me', summary='Usuário atual')
async def me(request: Request, db: Session = Depends(get_db)):
    if not _auth_enabled():
        return {'auth_enabled': False, 'user': None}
    user = _get_session_user(request, db)
    return {'auth_enabled': True, 'user': user.to_dict() if user else None}


# ---------------------------------------------------------------------------
# Projects CRUD
# ---------------------------------------------------------------------------
@router.get('/projects', summary='Lista projetos acessíveis')
async def list_projects(request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    q = db.query(Project)
    if _auth_enabled() and user is not None and user.role != 'admin':
        # apenas projetos em que é membro
        member_ids = [m.project_id for m in db.query(ProjectMember).filter(ProjectMember.user_id == user.id).all()]
        q = q.filter(Project.id.in_(member_ids)) if member_ids else q.filter(False)
    projects = q.order_by(Project.created_at.desc()).all()
    # enriquece com último scan
    out = []
    for p in projects:
        last = db.query(Scan).filter(Scan.project_id == p.id).order_by(Scan.created_at.desc()).first()
        out.append({
            **p.to_dict(),
            'last_scan': last.to_dict() if last else None,
            'scan_count': db.query(Scan).filter(Scan.project_id == p.id).count(),
        })
    return {'items': out, 'auth_enabled': _auth_enabled()}


@router.post('/projects', summary='Cria projeto')
async def create_project(req: ProjectCreate, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    name = (req.name or '').strip()
    if not name:
        raise HTTPException(status_code=400, detail='Nome obrigatório.')
    if len(name) > 128:
        raise HTTPException(status_code=400, detail='Nome muito longo (máx 128).')
    slug = _slugify(req.slug or name)
    if not slug or len(slug) > 64:
        raise HTTPException(status_code=400, detail='Slug inválido (use até 64 caracteres alfanuméricos/hífen).')
    if db.query(Project).filter(Project.slug == slug).first():
        raise HTTPException(status_code=409, detail='Slug já existe.')
    proj = Project(name=name, slug=slug, repo_url=req.repo_url, gate_default=req.gate_default or 0)
    # gera token de CI
    raw_token = generate_api_token()
    proj.api_token_hash = hash_token(raw_token)
    db.add(proj)
    db.commit()
    db.refresh(proj)
    # se auth ativo, adiciona criador como admin
    if _auth_enabled() and user is not None:
        db.add(ProjectMember(project_id=proj.id, user_id=user.id, role='admin'))
        db.commit()
    result = {**proj.to_dict(), 'ci_token': raw_token}
    return result


@router.get('/projects/{slug}', summary='Detalhe do projeto')
async def get_project(slug: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    scans = db.query(Scan).filter(Scan.project_id == proj.id).order_by(Scan.created_at.desc()).limit(50).all()
    return {
        'project': proj.to_dict(),
        'scans': [s.to_dict() for s in scans],
        'scan_count': db.query(Scan).filter(Scan.project_id == proj.id).count(),
    }


@router.patch('/projects/{slug}', summary='Atualiza projeto')
async def update_project(slug: str, req: ProjectUpdate, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    if req.name is not None:
        proj.name = req.name
    if req.repo_url is not None:
        proj.repo_url = req.repo_url
    if req.gate_default is not None:
        proj.gate_default = req.gate_default
    db.commit()
    db.refresh(proj)
    return proj.to_dict()


@router.delete('/projects/{slug}', summary='Remove projeto')
async def delete_project(slug: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    db.delete(proj)
    db.commit()
    return {'status': 'deleted', 'slug': slug}


@router.post('/projects/{slug}/rotate-token', summary='Rotaciona token de CI')
async def rotate_token(slug: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    raw = generate_api_token()
    proj.api_token_hash = hash_token(raw)
    db.commit()
    return {'ci_token': raw}


# ---------------------------------------------------------------------------
# Scan ingestion
# ---------------------------------------------------------------------------
def _extract_findings_from_report(report: dict, scan_id: str, db: Session) -> int:
    """Normaliza achados a partir de um relatório SADA JSON ou SARIF."""
    count = 0
    alerts = []
    if isinstance(report, dict):
        if 'alertas' in report:
            alerts = report.get('alertas') or []
        elif 'runs' in report:  # SARIF
            for run in report.get('runs', []):
                for res in run.get('results', []):
                    loc = (res.get('locations') or [{}])[0].get('physicalLocation', {})
                    region = loc.get('region', {}) or {}
                    alerts.append({
                        'tipo': res.get('ruleId'),
                        'mensagem': (res.get('message', {}) or {}).get('text'),
                        'arquivo': loc.get('artifactLocation', {}).get('uri'),
                        'linha': region.get('startLine'),
                        'coluna': region.get('startColumn'),
                    })
    for a in alerts:
        if count >= MAX_FINDINGS_PER_SCAN:
            break
        if not isinstance(a, dict):
            continue
        f = Finding(
            scan_id=scan_id,
            file=str(a.get('arquivo') or a.get('file') or a.get('origem') or 'unknown'),
            language=a.get('language'),
            line=a.get('linha') or a.get('line'),
            column=a.get('coluna') or a.get('column'),
            identifier=str(a.get('identificador') or a.get('origem') or '')[:256] or None,
            ast_type=a.get('tipo') or a.get('camada') and str(a.get('camada')),
            score=a.get('peso_atencao') or a.get('peso') or a.get('score'),
            message=str(a.get('mensagem') or a.get('message') or '')[:1024] or None,
        )
        db.add(f)
        count += 1
    return count


@router.post('/scans/ingest', summary='Ingere um scan (JSON/SARIF) em um projeto')
async def ingest_scan(req: ScanIngest, request: Request, db: Session = Depends(get_db)):
    # resolve projeto primeiro
    proj = None
    if req.project_id:
        proj = db.query(Project).filter(Project.id == req.project_id).first()
    elif req.project_slug:
        proj = db.query(Project).filter(Project.slug == req.project_slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    # acesso: usuário OU token de CI
    user = _get_session_user(request, db) if _auth_enabled() else None
    ci_ok = _verify_ci_token(proj, request)
    if not ci_ok:
        if _auth_enabled() and user is None:
            raise HTTPException(status_code=401, detail='Autenticação necessária.')
        _check_project_access(proj, user, db)

    report = req.report or {}
    try:
        payload_str = json.dumps(report, ensure_ascii=False)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail='Relatório inválido.')
    if len(payload_str.encode('utf-8')) > MAX_SCAN_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail='Relatório muito grande. Limite: 10MB.')
    # se report vazio, tenta ler body? já vem no payload
    total_alerts = 0
    if isinstance(report, dict):
        if 'alertas' in report:
            total_alerts = len(report.get('alertas') or [])
        elif 'runs' in report:
            total_alerts = sum(len(r.get('results', [])) for r in report.get('runs', []))

    # total_files: tenta extrair
    total_files = 0
    if isinstance(report, dict):
        total_files = report.get('total_files') or report.get('num_files') or 0
        if not total_files and 'arquivos' in report:
            total_files = len(report.get('arquivos') or [])

    gate_passed = True
    if proj.gate_default and proj.gate_default > 0:
        gate_passed = total_alerts <= proj.gate_default

    scan = Scan(
        project_id=proj.id,
        branch=req.branch,
        commit_sha=req.commit_sha,
        source=req.source or 'upload',
        model=req.model,
        quantized=req.quantized,
        total_files=total_files,
        total_alerts=total_alerts,
        gate_passed=gate_passed,
    )
    db.add(scan)
    db.commit()
    db.refresh(scan)

    # persiste payload em exports/
    try:
        os.makedirs(EXPORTS_DIR, exist_ok=True)
        path = os.path.join(EXPORTS_DIR, f'scan_{scan.id}.json')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(payload_str)
        scan.payload_path = f'exports/scan_{scan.id}.json'
        db.commit()
    except Exception:
        pass

    n = _extract_findings_from_report(report, scan.id, db)
    db.commit()

    return {'scan': scan.to_dict(), 'findings_count': n}


@router.post('/projects/{slug}/scans/upload', summary='Upload de arquivo JSON/SARIF para um projeto')
async def upload_scan_file(slug: str, request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    content = await file.read()
    try:
        report = json.loads(content.decode('utf-8'))
    except Exception:
        raise HTTPException(status_code=400, detail='Arquivo JSON inválido.')
    # reusa ingestão
    from fastapi import Request as _R
    # build ScanIngest manually
    si = ScanIngest(project_slug=slug, source='upload', report=report)
    return await ingest_scan(si, request, db)


@router.get('/projects/{slug}/scans', summary='Lista scans de um projeto')
async def list_scans(slug: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    scans = db.query(Scan).filter(Scan.project_id == proj.id).order_by(Scan.created_at.desc()).all()
    return {'items': [s.to_dict() for s in scans]}


@router.get('/scans/{scan_id}', summary='Detalhe do scan')
async def get_scan(scan_id: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    scan = db.query(Scan).filter(Scan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail='Scan não encontrado.')
    proj = db.query(Project).filter(Project.id == scan.project_id).first()
    _check_project_access(proj, user, db)
    findings = db.query(Finding).filter(Finding.scan_id == scan.id).all()
    return {'scan': scan.to_dict(), 'findings': [f.to_dict() for f in findings]}


@router.delete('/scans/{scan_id}', summary='Remove scan')
async def delete_scan(scan_id: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    scan = db.query(Scan).filter(Scan.id == scan_id).first()
    if not scan:
        raise HTTPException(status_code=404, detail='Scan não encontrado.')
    proj = db.query(Project).filter(Project.id == scan.project_id).first()
    _check_project_access(proj, user, db)
    db.delete(scan)
    db.commit()
    return {'status': 'deleted'}


# ---------------------------------------------------------------------------
# Métricas / evolução
# ---------------------------------------------------------------------------
@router.get('/projects/{slug}/metrics', summary='Métricas agregadas do projeto')
async def project_metrics(slug: str, request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    scans = db.query(Scan).filter(Scan.project_id == proj.id).order_by(Scan.created_at.asc()).all()
    timeline = [{'date': s.created_at.isoformat(), 'alerts': s.total_alerts, 'files': s.total_files, 'gate': s.gate_passed} for s in scans]
    # top files by findings
    top_files = db.query(Finding.file, func.count(Finding.id).label('c')).filter(
        Finding.scan_id.in_([s.id for s in scans])
    ).group_by(Finding.file).order_by(func.count(Finding.id).desc()).limit(10).all() if scans else []
    # languages
    langs = db.query(Finding.language, func.count(Finding.id).label('c')).filter(
        Finding.scan_id.in_([s.id for s in scans])
    ).group_by(Finding.language).all() if scans else []
    return {
        'project': proj.to_dict(),
        'scan_count': len(scans),
        'total_alerts': sum(s.total_alerts for s in scans),
        'timeline': timeline,
        'top_files': [{'file': r[0], 'count': r[1]} for r in top_files],
        'languages': [{'language': r[0] or 'unknown', 'count': r[1]} for r in langs],
    }


@router.get('/projects/{slug}/compare', summary='Compara dois scans do projeto')
async def compare_project_scans(slug: str, request: Request, a: str = Query(...), b: str = Query(...), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    proj = db.query(Project).filter(Project.slug == slug).first()
    if not proj:
        raise HTTPException(status_code=404, detail='Projeto não encontrado.')
    _check_project_access(proj, user, db)
    sa = db.query(Scan).filter(Scan.id == a, Scan.project_id == proj.id).first()
    sb = db.query(Scan).filter(Scan.id == b, Scan.project_id == proj.id).first()
    if not sa or not sb:
        raise HTTPException(status_code=404, detail='Scan não encontrado.')
    fa = db.query(Finding).filter(Finding.scan_id == sa.id).all()
    fb = db.query(Finding).filter(Finding.scan_id == sb.id).all()
    keys = lambda f: (f.file, f.line, f.identifier, f.ast_type)
    seta = {keys(f) for f in fa}
    setb = {keys(f) for f in fb}
    return {
        'scan_a': sa.to_dict(), 'scan_b': sb.to_dict(),
        'alerts_delta': sb.total_alerts - sa.total_alerts,
        'new_findings': [f.to_dict() for f in fb if keys(f) not in seta],
        'fixed_findings': [f.to_dict() for f in fa if keys(f) not in setb],
    }
