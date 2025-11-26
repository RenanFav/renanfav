"""
Configurações centralizadas do Jurema Legal Agent.

Utiliza Pydantic para validação e tipagem forte.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabricksSettings(BaseSettings):
    """Configurações de conexão com Databricks."""
    
    model_config = SettingsConfigDict(
        env_prefix="DATABRICKS_",
        extra="ignore"
    )
    
    server_hostname: Optional[str] = Field(default=None, description="Hostname do servidor Databricks")
    http_path: Optional[str] = Field(default=None, description="HTTP path do warehouse")
    token: Optional[str] = Field(default=None, description="Token de acesso")
    catalog: Optional[str] = Field(default=None, description="Catálogo do Unity Catalog")
    schema_name: Optional[str] = Field(default=None, alias="schema", description="Schema do banco")
    table: Optional[str] = Field(default=None, description="Tabela de documentos")
    
    @property
    def is_configured(self) -> bool:
        """Verifica se todas as configurações necessárias estão presentes."""
        return all([
            self.server_hostname,
            self.http_path,
            self.token,
            self.catalog,
            self.schema_name,
            self.table
        ])
    
    @property
    def full_table_name(self) -> str:
        """Retorna o nome completo da tabela."""
        return f"{self.catalog}.{self.schema_name}.{self.table}"


class FaissSettings(BaseSettings):
    """Configurações do FAISS Vector Database."""
    
    model_config = SettingsConfigDict(
        env_prefix="FAISS_",
        extra="ignore"
    )
    
    index_path: Path = Field(default=Path("./faiss_index"), description="Caminho do índice FAISS")
    index_type: str = Field(default="IndexFlatL2", description="Tipo de índice FAISS")
    
    @field_validator("index_type")
    @classmethod
    def validate_index_type(cls, v: str) -> str:
        valid_types = {"IndexFlatL2", "IndexFlatIP", "IndexIVFFlat", "IndexHNSWFlat"}
        if v not in valid_types:
            raise ValueError(f"Tipo de índice inválido. Opções: {valid_types}")
        return v


class EmbeddingSettings(BaseSettings):
    """Configurações do modelo de embeddings."""
    
    model_config = SettingsConfigDict(
        env_prefix="EMBEDDING_",
        extra="ignore"
    )
    
    model_name: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        description="Nome do modelo de embeddings"
    )
    dimension: int = Field(default=768, description="Dimensão dos embeddings")
    batch_size: int = Field(default=32, description="Tamanho do batch para processamento")
    cache_size: int = Field(default=1000, description="Tamanho do cache LRU")


class LLMSettings(BaseSettings):
    """Configurações do modelo LLM."""
    
    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        extra="ignore"
    )
    
    model_id: str = Field(default="Jurema-br/Jurema-7B", description="ID do modelo no HuggingFace")
    max_new_tokens: int = Field(default=2048, ge=1, le=8192, description="Máximo de tokens gerados")
    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="Temperatura de amostragem")
    top_p: float = Field(default=0.95, ge=0.0, le=1.0, description="Nucleus sampling")
    device_map: str = Field(default="auto", description="Mapeamento de dispositivo")
    load_in_8bit: bool = Field(default=False, description="Carregar modelo em 8-bit")
    load_in_4bit: bool = Field(default=False, description="Carregar modelo em 4-bit")


class RAGSettings(BaseSettings):
    """Configurações do pipeline RAG."""
    
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        extra="ignore"
    )
    
    top_k: int = Field(default=5, ge=1, le=20, description="Número de documentos recuperados")
    min_score: float = Field(default=0.1, ge=0.0, le=1.0, description="Score mínimo de relevância")
    chunk_size: int = Field(default=1000, description="Tamanho do chunk para splitting")
    chunk_overlap: int = Field(default=200, description="Overlap entre chunks")


class AppSettings(BaseSettings):
    """Configurações gerais da aplicação."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    app_name: str = Field(default="Jurema Legal", description="Nome da aplicação")
    debug: bool = Field(default=False, description="Modo debug")
    log_level: str = Field(default="INFO", description="Nível de log")
    
    # Sub-configurações
    databricks: DatabricksSettings = Field(default_factory=DatabricksSettings)
    faiss: FaissSettings = Field(default_factory=FaissSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    
    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        v_upper = v.upper()
        if v_upper not in valid_levels:
            raise ValueError(f"Nível de log inválido. Opções: {valid_levels}")
        return v_upper


@lru_cache()
def get_settings() -> AppSettings:
    """
    Retorna instância singleton das configurações.
    
    Usa cache para garantir que as configurações sejam lidas apenas uma vez.
    """
    return AppSettings()


# Alias para compatibilidade
Config = get_settings()
