"""
Sistema de logging estruturado do Jurema Legal Agent.

Fornece logging consistente com suporte a:
- Formatação colorida para console
- Logging estruturado (JSON) para produção
- Métricas de performance
- Context managers para operações
"""

import functools
import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Generator, Optional

# Tentar importar colorama para cores no Windows
try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init()
    COLORS_AVAILABLE = True
except ImportError:
    COLORS_AVAILABLE = False
    
    # Mock para quando colorama não está disponível
    class Fore:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ""
    
    class Style:
        RESET_ALL = BRIGHT = DIM = ""


@dataclass
class OperationMetrics:
    """Métricas de uma operação."""
    
    operation: str
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    success: bool = True
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def complete(self, success: bool = True, error: Optional[str] = None) -> None:
        """Finaliza a operação."""
        self.end_time = datetime.now()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000
        self.success = success
        self.error = error
    
    def to_dict(self) -> dict[str, Any]:
        """Converte para dicionário."""
        return {
            "operation": self.operation,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
            **self.metadata
        }


class ColoredFormatter(logging.Formatter):
    """Formatter com cores para console."""
    
    LEVEL_COLORS = {
        logging.DEBUG: Fore.CYAN,
        logging.INFO: Fore.GREEN,
        logging.WARNING: Fore.YELLOW,
        logging.ERROR: Fore.RED,
        logging.CRITICAL: Fore.RED + Style.BRIGHT,
    }
    
    def format(self, record: logging.LogRecord) -> str:
        # Adicionar cor ao nível
        color = self.LEVEL_COLORS.get(record.levelno, "")
        record.levelname = f"{color}{record.levelname}{Style.RESET_ALL}"
        
        # Adicionar cor ao nome do logger
        record.name = f"{Fore.BLUE}{record.name}{Style.RESET_ALL}"
        
        return super().format(record)


class StructuredFormatter(logging.Formatter):
    """Formatter para logs estruturados (JSON-like)."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        # Adicionar dados extras se existirem
        if hasattr(record, "extra_data"):
            log_data.update(record.extra_data)
        
        # Adicionar informação de exceção se existir
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return str(log_data)


def setup_logger(
    name: str,
    level: str = "INFO",
    use_colors: bool = True,
    structured: bool = False
) -> logging.Logger:
    """
    Configura um logger com as opções especificadas.
    
    Args:
        name: Nome do logger
        level: Nível de log (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        use_colors: Se deve usar cores no console
        structured: Se deve usar formato estruturado
    
    Returns:
        Logger configurado
    """
    logger = logging.getLogger(name)
    
    # Evitar adicionar handlers duplicados
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, level.upper()))
    
    # Handler para console
    console_handler = logging.StreamHandler(sys.stdout)
    
    if structured:
        formatter = StructuredFormatter()
    elif use_colors and COLORS_AVAILABLE:
        formatter = ColoredFormatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Evitar propagação para o root logger
    logger.propagate = False
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Obtém um logger já configurado ou cria um novo.
    
    Args:
        name: Nome do logger (geralmente __name__ do módulo)
    
    Returns:
        Logger configurado
    """
    # Importar configurações aqui para evitar import circular
    try:
        from config import get_settings
        settings = get_settings()
        level = settings.log_level
    except Exception:
        level = "INFO"
    
    return setup_logger(name, level=level)


@contextmanager
def log_operation(
    logger: logging.Logger,
    operation: str,
    **metadata: Any
) -> Generator[OperationMetrics, None, None]:
    """
    Context manager para logging de operações com métricas.
    
    Uso:
        with log_operation(logger, "processar_documento", doc_id="123") as metrics:
            # fazer operação
            metrics.metadata["items_processed"] = 10
    
    Args:
        logger: Logger a usar
        operation: Nome da operação
        **metadata: Metadados adicionais
    
    Yields:
        OperationMetrics para adicionar dados durante a operação
    """
    metrics = OperationMetrics(operation=operation, metadata=metadata)
    logger.info(f"Iniciando: {operation}", extra={"extra_data": metadata})
    
    try:
        yield metrics
        metrics.complete(success=True)
        logger.info(
            f"Concluído: {operation} ({metrics.duration_ms:.2f}ms)",
            extra={"extra_data": metrics.to_dict()}
        )
    except Exception as e:
        metrics.complete(success=False, error=str(e))
        logger.error(
            f"Falha: {operation} ({metrics.duration_ms:.2f}ms) - {e}",
            extra={"extra_data": metrics.to_dict()},
            exc_info=True
        )
        raise


def log_performance(logger: logging.Logger, operation: Optional[str] = None) -> Callable:
    """
    Decorator para logging de performance de funções.
    
    Uso:
        @log_performance(logger, "processar_batch")
        def processar_batch(items):
            ...
    
    Args:
        logger: Logger a usar
        operation: Nome da operação (padrão: nome da função)
    
    Returns:
        Decorator configurado
    """
    def decorator(func: Callable) -> Callable:
        op_name = operation or func.__name__
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                duration = (time.perf_counter() - start) * 1000
                logger.debug(f"{op_name} completado em {duration:.2f}ms")
                return result
            except Exception as e:
                duration = (time.perf_counter() - start) * 1000
                logger.error(f"{op_name} falhou após {duration:.2f}ms: {e}")
                raise
        
        return wrapper
    return decorator


# Logger principal da aplicação
app_logger = get_logger("jurema")
