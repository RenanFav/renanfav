"""
Exceções customizadas do Jurema Legal Agent.

Hierarquia de exceções para tratamento granular de erros.
"""

from typing import Any, Optional


class JuremaError(Exception):
    """Exceção base para todos os erros do Jurema."""
    
    def __init__(
        self,
        message: str,
        details: Optional[dict[str, Any]] = None,
        cause: Optional[Exception] = None
    ):
        self.message = message
        self.details = details or {}
        self.cause = cause
        super().__init__(self.message)
    
    def __str__(self) -> str:
        base = self.message
        if self.details:
            base += f" | Detalhes: {self.details}"
        if self.cause:
            base += f" | Causa: {self.cause}"
        return base


# === Erros de Configuração ===

class ConfigurationError(JuremaError):
    """Erro de configuração do sistema."""
    pass


class MissingConfigError(ConfigurationError):
    """Configuração obrigatória ausente."""
    
    def __init__(self, config_name: str):
        super().__init__(
            f"Configuração obrigatória ausente: {config_name}",
            details={"config_name": config_name}
        )


# === Erros de Conexão ===

class ConnectionError(JuremaError):
    """Erro de conexão com serviço externo."""
    pass


class DatabricksConnectionError(ConnectionError):
    """Erro de conexão com Databricks."""
    
    def __init__(self, message: str = "Falha ao conectar ao Databricks", cause: Optional[Exception] = None):
        super().__init__(message, cause=cause)


class DatabricksQueryError(ConnectionError):
    """Erro ao executar query no Databricks."""
    
    def __init__(self, query: str, cause: Optional[Exception] = None):
        super().__init__(
            "Erro ao executar query no Databricks",
            details={"query": query[:200] + "..." if len(query) > 200 else query},
            cause=cause
        )


# === Erros de Vector DB ===

class VectorDBError(JuremaError):
    """Erro relacionado ao banco vetorial."""
    pass


class IndexNotFoundError(VectorDBError):
    """Índice FAISS não encontrado."""
    
    def __init__(self, path: str):
        super().__init__(
            f"Índice FAISS não encontrado em: {path}",
            details={"path": path}
        )


class IndexCorruptedError(VectorDBError):
    """Índice FAISS corrompido."""
    
    def __init__(self, path: str, cause: Optional[Exception] = None):
        super().__init__(
            f"Índice FAISS corrompido em: {path}",
            details={"path": path},
            cause=cause
        )


class EmptyIndexError(VectorDBError):
    """Índice FAISS vazio."""
    
    def __init__(self):
        super().__init__(
            "O índice FAISS está vazio. Execute a ingestão de documentos primeiro."
        )


# === Erros de Embedding ===

class EmbeddingError(JuremaError):
    """Erro relacionado a embeddings."""
    pass


class ModelLoadError(EmbeddingError):
    """Erro ao carregar modelo de embedding."""
    
    def __init__(self, model_name: str, cause: Optional[Exception] = None):
        super().__init__(
            f"Falha ao carregar modelo de embedding: {model_name}",
            details={"model_name": model_name},
            cause=cause
        )


class EmbeddingGenerationError(EmbeddingError):
    """Erro ao gerar embedding."""
    
    def __init__(self, text_preview: str, cause: Optional[Exception] = None):
        super().__init__(
            "Falha ao gerar embedding para texto",
            details={"text_preview": text_preview[:100] + "..." if len(text_preview) > 100 else text_preview},
            cause=cause
        )


# === Erros de LLM ===

class LLMError(JuremaError):
    """Erro relacionado ao LLM."""
    pass


class LLMLoadError(LLMError):
    """Erro ao carregar modelo LLM."""
    
    def __init__(self, model_id: str, cause: Optional[Exception] = None):
        super().__init__(
            f"Falha ao carregar modelo LLM: {model_id}",
            details={"model_id": model_id},
            cause=cause
        )


class LLMGenerationError(LLMError):
    """Erro durante geração de texto."""
    
    def __init__(self, cause: Optional[Exception] = None):
        super().__init__(
            "Falha durante geração de resposta do LLM",
            cause=cause
        )


class LLMTimeoutError(LLMError):
    """Timeout durante geração."""
    
    def __init__(self, timeout_seconds: float):
        super().__init__(
            f"Timeout durante geração do LLM após {timeout_seconds}s",
            details={"timeout_seconds": timeout_seconds}
        )


# === Erros de Ingestão ===

class IngestionError(JuremaError):
    """Erro durante ingestão de documentos."""
    pass


class DocumentParseError(IngestionError):
    """Erro ao parsear documento."""
    
    def __init__(self, doc_id: str, cause: Optional[Exception] = None):
        super().__init__(
            f"Falha ao processar documento: {doc_id}",
            details={"doc_id": doc_id},
            cause=cause
        )


class EmptyDocumentError(IngestionError):
    """Documento sem conteúdo."""
    
    def __init__(self, doc_id: str):
        super().__init__(
            f"Documento sem conteúdo: {doc_id}",
            details={"doc_id": doc_id}
        )


# === Erros de RAG ===

class RAGError(JuremaError):
    """Erro no pipeline RAG."""
    pass


class NoRelevantDocumentsError(RAGError):
    """Nenhum documento relevante encontrado."""
    
    def __init__(self, query: str):
        super().__init__(
            "Nenhum documento relevante encontrado para a consulta",
            details={"query": query[:100] + "..." if len(query) > 100 else query}
        )
