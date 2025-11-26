"""
Health Check e Diagnóstico do Sistema.

Fornece verificações de saúde dos componentes e diagnósticos
para troubleshooting.
"""

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from logger import get_logger

logger = get_logger(__name__)


class HealthStatus(Enum):
    """Status de saúde de um componente."""
    
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class ComponentHealth:
    """Saúde de um componente individual."""
    
    name: str
    status: HealthStatus
    message: str
    latency_ms: Optional[float] = None
    details: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "latency_ms": self.latency_ms,
            "details": self.details
        }


@dataclass
class SystemHealth:
    """Saúde geral do sistema."""
    
    status: HealthStatus
    timestamp: datetime
    components: list[ComponentHealth]
    version: str
    
    @property
    def is_healthy(self) -> bool:
        return self.status == HealthStatus.HEALTHY
    
    def to_dict(self) -> dict:
        return {
            "status": self.status.value,
            "timestamp": self.timestamp.isoformat(),
            "version": self.version,
            "components": [c.to_dict() for c in self.components]
        }


class HealthChecker:
    """
    Verificador de saúde do sistema.
    
    Realiza checks em todos os componentes e retorna status consolidado.
    """
    
    def __init__(self):
        self._checks = []
    
    def _timed_check(self, name: str, check_func) -> ComponentHealth:
        """Executa check com medição de tempo."""
        start = time.perf_counter()
        
        try:
            result = check_func()
            latency = (time.perf_counter() - start) * 1000
            
            if isinstance(result, ComponentHealth):
                result.latency_ms = latency
                return result
            
            return ComponentHealth(
                name=name,
                status=HealthStatus.HEALTHY if result else HealthStatus.UNHEALTHY,
                message="OK" if result else "Check failed",
                latency_ms=latency
            )
            
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return ComponentHealth(
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=str(e)[:200],
                latency_ms=latency
            )
    
    def check_config(self) -> ComponentHealth:
        """Verifica configurações."""
        try:
            from config import get_settings
            
            settings = get_settings()
            issues = []
            
            if not settings.databricks.is_configured:
                issues.append("Databricks não configurado")
            
            if settings.llm.load_in_4bit and settings.llm.load_in_8bit:
                issues.append("4-bit e 8-bit não podem estar ativos simultaneamente")
            
            if issues:
                return ComponentHealth(
                    name="config",
                    status=HealthStatus.DEGRADED,
                    message="; ".join(issues),
                    details={"issues": issues}
                )
            
            return ComponentHealth(
                name="config",
                status=HealthStatus.HEALTHY,
                message="Configurações válidas"
            )
            
        except Exception as e:
            return ComponentHealth(
                name="config",
                status=HealthStatus.UNHEALTHY,
                message=f"Erro ao carregar configurações: {e}"
            )
    
    def check_vector_db(self) -> ComponentHealth:
        """Verifica banco vetorial."""
        try:
            from vector_db import get_vector_db
            
            db = get_vector_db()
            stats = db.get_stats()
            
            if stats.total_documents == 0:
                return ComponentHealth(
                    name="vector_db",
                    status=HealthStatus.DEGRADED,
                    message="Índice vazio - execute ingestão",
                    details={"documents": 0}
                )
            
            return ComponentHealth(
                name="vector_db",
                status=HealthStatus.HEALTHY,
                message=f"{stats.total_documents} documentos indexados",
                details={
                    "documents": stats.total_documents,
                    "index_type": stats.index_type,
                    "dimension": stats.dimension,
                    "size_mb": stats.size_bytes / 1024 / 1024
                }
            )
            
        except Exception as e:
            return ComponentHealth(
                name="vector_db",
                status=HealthStatus.UNHEALTHY,
                message=f"Erro no Vector DB: {e}"
            )
    
    def check_embeddings(self) -> ComponentHealth:
        """Verifica modelo de embeddings."""
        try:
            from embeddings import get_embedding_model
            
            model = get_embedding_model()
            
            # Teste rápido
            test_embedding = model.get_embedding("teste de embedding")
            
            if len(test_embedding) != model.dimension:
                return ComponentHealth(
                    name="embeddings",
                    status=HealthStatus.DEGRADED,
                    message=f"Dimensão inesperada: {len(test_embedding)} vs {model.dimension}"
                )
            
            cache_stats = model.get_cache_stats()
            
            return ComponentHealth(
                name="embeddings",
                status=HealthStatus.HEALTHY,
                message="Modelo de embeddings funcionando",
                details={
                    "dimension": model.dimension,
                    "cache_size": cache_stats["size"],
                    "cache_hit_rate": cache_stats["hit_rate"]
                }
            )
            
        except Exception as e:
            return ComponentHealth(
                name="embeddings",
                status=HealthStatus.UNHEALTHY,
                message=f"Erro no modelo de embeddings: {e}"
            )
    
    def check_llm(self, load_if_needed: bool = False) -> ComponentHealth:
        """
        Verifica modelo LLM.
        
        Args:
            load_if_needed: Se deve carregar o modelo se não estiver carregado
        """
        try:
            from jurema_model import get_llm
            
            llm = get_llm()
            
            if not llm.is_loaded:
                if load_if_needed:
                    llm.load()
                else:
                    return ComponentHealth(
                        name="llm",
                        status=HealthStatus.DEGRADED,
                        message="Modelo não carregado (será carregado sob demanda)",
                        details={"loaded": False}
                    )
            
            info = llm.get_info()
            
            return ComponentHealth(
                name="llm",
                status=HealthStatus.HEALTHY,
                message=f"Modelo carregado em {info.device}",
                details={
                    "model_id": info.model_id,
                    "device": info.device,
                    "dtype": info.dtype,
                    "quantization": info.quantization,
                    "memory_mb": info.memory_footprint_mb
                }
            )
            
        except Exception as e:
            return ComponentHealth(
                name="llm",
                status=HealthStatus.UNHEALTHY,
                message=f"Erro no LLM: {e}"
            )
    
    def check_databricks(self) -> ComponentHealth:
        """Verifica conexão com Databricks."""
        try:
            from config import get_settings
            
            settings = get_settings()
            
            if not settings.databricks.is_configured:
                return ComponentHealth(
                    name="databricks",
                    status=HealthStatus.DEGRADED,
                    message="Não configurado (opcional para uso local)"
                )
            
            from databricks_connector import get_databricks_connector
            
            connector = get_databricks_connector()
            
            if connector.test_connection():
                count = connector.count_documents()
                return ComponentHealth(
                    name="databricks",
                    status=HealthStatus.HEALTHY,
                    message=f"Conectado - {count} documentos na tabela",
                    details={
                        "host": settings.databricks.server_hostname,
                        "table": settings.databricks.full_table_name,
                        "document_count": count
                    }
                )
            else:
                return ComponentHealth(
                    name="databricks",
                    status=HealthStatus.UNHEALTHY,
                    message="Falha no teste de conexão"
                )
                
        except Exception as e:
            return ComponentHealth(
                name="databricks",
                status=HealthStatus.UNHEALTHY,
                message=f"Erro de conexão: {e}"
            )
    
    def check_python_environment(self) -> ComponentHealth:
        """Verifica ambiente Python."""
        import platform
        
        try:
            import torch
            cuda_available = torch.cuda.is_available()
            cuda_device = torch.cuda.get_device_name() if cuda_available else None
        except ImportError:
            cuda_available = False
            cuda_device = None
        
        return ComponentHealth(
            name="environment",
            status=HealthStatus.HEALTHY,
            message=f"Python {platform.python_version()}",
            details={
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "cuda_available": cuda_available,
                "cuda_device": cuda_device
            }
        )
    
    def run_all_checks(self, include_llm: bool = False) -> SystemHealth:
        """
        Executa todos os checks de saúde.
        
        Args:
            include_llm: Se deve verificar o LLM (pode ser lento)
        
        Returns:
            SystemHealth com status consolidado
        """
        from __init__ import __version__
        
        components = [
            self._timed_check("environment", self.check_python_environment),
            self._timed_check("config", self.check_config),
            self._timed_check("vector_db", self.check_vector_db),
            self._timed_check("embeddings", self.check_embeddings),
            self._timed_check("databricks", self.check_databricks),
        ]
        
        if include_llm:
            components.append(self._timed_check("llm", lambda: self.check_llm(load_if_needed=False)))
        
        # Determinar status geral
        statuses = [c.status for c in components]
        
        if HealthStatus.UNHEALTHY in statuses:
            overall_status = HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses:
            overall_status = HealthStatus.DEGRADED
        else:
            overall_status = HealthStatus.HEALTHY
        
        return SystemHealth(
            status=overall_status,
            timestamp=datetime.now(),
            components=components,
            version=__version__
        )


def run_diagnostics() -> str:
    """
    Executa diagnósticos completos e retorna relatório.
    
    Returns:
        Relatório formatado
    """
    checker = HealthChecker()
    health = checker.run_all_checks(include_llm=True)
    
    lines = [
        "=" * 60,
        "DIAGNÓSTICO DO SISTEMA - JUREMA LEGAL",
        "=" * 60,
        f"Status Geral: {health.status.value.upper()}",
        f"Versão: {health.version}",
        f"Timestamp: {health.timestamp.isoformat()}",
        "",
        "COMPONENTES:",
        "-" * 40,
    ]
    
    for comp in health.components:
        status_icon = {
            HealthStatus.HEALTHY: "✅",
            HealthStatus.DEGRADED: "⚠️",
            HealthStatus.UNHEALTHY: "❌",
            HealthStatus.UNKNOWN: "❓"
        }.get(comp.status, "❓")
        
        lines.append(f"{status_icon} {comp.name.upper()}")
        lines.append(f"   Status: {comp.status.value}")
        lines.append(f"   Mensagem: {comp.message}")
        
        if comp.latency_ms:
            lines.append(f"   Latência: {comp.latency_ms:.1f}ms")
        
        if comp.details:
            for key, value in comp.details.items():
                lines.append(f"   {key}: {value}")
        
        lines.append("")
    
    lines.append("=" * 60)
    
    return "\n".join(lines)


# CLI
if __name__ == "__main__":
    print(run_diagnostics())
