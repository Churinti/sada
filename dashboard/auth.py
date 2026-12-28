import os
import secrets
import time
from typing import Optional

from fastapi import HTTPException, Request, Response
from sqlalchemy.orm import Session

from dashboard.database.schema import User

SESSION_COOKIE = 'sada_session'
SESSION_TTL_SECONDS = int(os.environ.get('SADA_SESSION_TTL', str(12 * 3600)))

# Sessões em memória (MVP): token -> (user_id, criado_em)
_SESSIONS: dict = {}


def auth_enabled() -> bool:
    return os.environ.get('SADA_AUTH_REQUIRED', '0') == '1'


def _limpar_expiradas() -> None:
    agora = time.time()
    for token in [t for t, (_, ts) in list(_SESSIONS.items()) if agora - ts > SESSION_TTL_SECONDS]:
        _SESSIONS.pop(token, None)


def create_session(user_id: str) -> str:
    _limpar_expiradas()
    token = secrets.token_urlsafe(32)
    _SESSIONS[token] = (user_id, time.time())
    return token


def delete_session(request: Request) -> None:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        _SESSIONS.pop(token, None)


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    proto = request.headers.get('x-forwarded-proto', '').lower()
    secure = request.url.scheme == 'https' or proto == 'https'
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite='lax',
        max_age=SESSION_TTL_SECONDS,
        secure=secure,
    )


def get_session_user(request: Request, db: Session) -> Optional[User]:
    if not auth_enabled():
        return None
    _limpar_expiradas()
    token = request.cookies.get(SESSION_COOKIE)
    entry = _SESSIONS.get(token) if token else None
    if not entry:
        return None
    uid, _ = entry
    return db.query(User).filter(User.id == uid).first()


def require_user(request: Request, db: Session) -> Optional[User]:
    if not auth_enabled():
        return None
    user = get_session_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail='Autenticação necessária.')
    return user
