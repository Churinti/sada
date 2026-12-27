from sqlalchemy import create_engine, Column, String, Integer, Float, DateTime, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import uuid
import os

Base = declarative_base()

class AnalysisHistory(Base):
    __tablename__ = 'historico_analises'
    
    # Identificação
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False, index=True)
    
    # Configuração da análise
    pooling_method = Column(String(20), nullable=False)
    threshold = Column(Float, default=0.01)
    
    # Métricas principais (para queries rápidas)
    num_nodes = Column(Integer, nullable=False)
    num_edges = Column(Integer, nullable=False)
    density = Column(Float, nullable=False)
    alert_count = Column(Integer, default=0)
    
    # Métricas de qualidade (se disponível)
    f1_score = Column(Float, nullable=True)
    precision = Column(Float, nullable=True)
    recall = Column(Float, nullable=True)
    
    # Metadados temporais
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    processing_time_ms = Column(Integer, nullable=True)
    
    # Referência ao arquivo JSON completo
    json_path = Column(String(512), nullable=False)
    
    # Metadados adicionais (flexível)
    extra_data = Column(JSON, nullable=True)  # 'metadata' é reservado pelo SQLAlchemy
    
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
            'json_path': self.json_path
        }

# Inicialização do banco
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
engine = create_engine(f'sqlite:///{os.path.join(BASE_DIR, "dashboard.db")}', connect_args={"check_same_thread": False})
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
