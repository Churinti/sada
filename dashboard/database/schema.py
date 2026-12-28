from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, JSON, Boolean, ForeignKey, Text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from datetime import datetime, timezone
import uuid
import os
import hashlib
import secrets

Base = declarative_base()


def utcnow():
    """UTC sem timezone (compatível com os registros já gravados no SQLite)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Legado — mantido para compatibilidade com análises ao vivo / histórico antigo
# ---------------------------------------------------------------------------
class AnalysisHistory(Base):
    __tablename__ = 'historico_analises'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False, index=True)
    pooling_method = Column(String(20), nullable=False)
    threshold = Column(Float, default=0.01)
    num_nodes = Column(Integer, nullable=False)
    num_edges = Column(Integer, nullable=False)
    density = Column(Float, nullable=False)
    alert_count = Column(Integer, default=0)
    f1_score = Column(Float, nullable=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)
    processing_time_ms = Column(Integer, nullable=True)
    json_path = Column(String(512), nullable=False)
    extra_data = Column(JSON, nullable=True)

    def to_dict(self):
        return {
            'id': self.id,
            'filename': self.filename,
            'pooling_method': self.pooling_method,
            'num_nodes': self.num_nodes,
            'num_edges': self.num_edges,
            'density': round(self.density, 4),
            'alert_count': self.alert_count,
            'f1_score': round(self.f1_score, 4) if self.f1_score else None,
            'created_at': self.created_at.isoformat(),
            'processing_time_ms': self.processing_time_ms,
            'json_path': self.json_path,
        }


# ---------------------------------------------------------------------------
# Multi-projeto
# ---------------------------------------------------------------------------
class Project(Base):
    __tablename__ = 'projects'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    slug = Column(String(64), unique=True, index=True, nullable=False)
    name = Column(String(128), nullable=False)
    repo_url = Column(String(512), nullable=True)
    gate_default = Column(Integer, default=0)  # max alertas aceitos
    api_token_hash = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)

    scans = relationship('Scan', back_populates='project', cascade='all, delete-orphan')
    members = relationship('ProjectMember', back_populates='project', cascade='all, delete-orphan')

    def to_dict(self):
        return {
            'id': self.id,
            'slug': self.slug,
            'name': self.name,
            'repo_url': self.repo_url,
            'gate_default': self.gate_default,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
        }


class Scan(Base):
    __tablename__ = 'scans'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    project_id = Column(String(36), ForeignKey('projects.id'), index=True, nullable=False)
    created_at = Column(DateTime, default=utcnow, index=True)
    branch = Column(String(128), nullable=True)
    commit_sha = Column(String(64), nullable=True)
    source = Column(String(32), default='upload')  # ci, cli, upload, live
    model = Column(String(64), nullable=True)
    quantized = Column(String(8), nullable=True)  # fp32 / int8
    total_files = Column(Integer, default=0)
    total_alerts = Column(Integer, default=0)
    gate_passed = Column(Boolean, default=True)
    payload_path = Column(String(512), nullable=True)
    extra_data = Column(JSON, nullable=True)

    project = relationship('Project', back_populates='scans')
    findings = relationship('Finding', back_populates='scan', cascade='all, delete-orphan')

    def to_dict(self):
        return {
            'id': self.id,
            'project_id': self.project_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'branch': self.branch,
            'commit_sha': self.commit_sha,
            'source': self.source,
            'model': self.model,
            'quantized': self.quantized,
            'total_files': self.total_files,
            'total_alerts': self.total_alerts,
            'gate_passed': self.gate_passed,
            'payload_path': self.payload_path,
        }


class Finding(Base):
    __tablename__ = 'findings'

    id = Column(Integer, primary_key=True, autoincrement=True)
    scan_id = Column(String(36), ForeignKey('scans.id'), index=True, nullable=False)
    file = Column(String(512), index=True)
    language = Column(String(32), nullable=True)
    line = Column(Integer, nullable=True)
    column = Column(Integer, nullable=True)
    identifier = Column(String(256), nullable=True)
    ast_type = Column(String(64), nullable=True)
    score = Column(Float, nullable=True)
    message = Column(Text, nullable=True)

    scan = relationship('Scan', back_populates='findings')

    def to_dict(self):
        return {
            'id': self.id,
            'scan_id': self.scan_id,
            'file': self.file,
            'language': self.language,
            'line': self.line,
            'column': self.column,
            'identifier': self.identifier,
            'ast_type': self.ast_type,
            'score': self.score,
            'message': self.message,
        }


class User(Base):
    __tablename__ = 'users'

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username = Column(String(64), unique=True, index=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(16), default='viewer')  # admin / editor / viewer
    created_at = Column(DateTime, default=utcnow)

    memberships = relationship('ProjectMember', back_populates='user', cascade='all, delete-orphan')

    def to_dict(self):
        return {
            'id': self.id,
            'username': self.username,
            'role': self.role,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class ProjectMember(Base):
    __tablename__ = 'project_members'

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(String(36), ForeignKey('projects.id'), index=True, nullable=False)
    user_id = Column(String(36), ForeignKey('users.id'), index=True, nullable=False)
    role = Column(String(16), default='viewer')

    project = relationship('Project', back_populates='members')
    user = relationship('User', back_populates='memberships')


# ---------------------------------------------------------------------------
# Inicialização do banco
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
engine = create_engine(
    f'sqlite:///{os.path.join(BASE_DIR, "dashboard.db")}',
    connect_args={"check_same_thread": False},
)
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Utilitários de segurança
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=16384, r=8, p=1, dklen=32)
    return salt.hex() + ':' + dk.hex()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(':')
        salt = bytes.fromhex(salt_hex)
        dk = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=16384, r=8, p=1, dklen=32)
        return secrets.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def generate_api_token() -> str:
    return secrets.token_urlsafe(32)
