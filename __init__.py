"""
Jurema Legal Agent - Assistente Jurídico Inteligente da Light S.A.

Este pacote fornece um sistema de assistência jurídica baseado em:
- LLM (Jurema-7B) para geração de respostas
- RAG (Retrieval-Augmented Generation) para contexto
- FAISS para busca vetorial de documentos

Uso básico:
    from agent_logic import run_agent
    
    resposta, documentos = run_agent("Sua pergunta jurídica aqui")
    print(resposta)
"""

__version__ = "2.0.0"
__author__ = "Equipe de Ciência de Dados - Light S.A."
__email__ = "renan.favaro_sysmanager@light.com.br"

# Exports principais
from agent_logic import JuremaAgent, run_agent, get_agent
from config import get_settings, Config
from embeddings import get_embedding, get_embedding_model
from vector_db import search_documents, get_vector_db
from jurema_model import JuremaLLM, get_llm

__all__ = [
    # Agente
    "JuremaAgent",
    "run_agent",
    "get_agent",
    
    # Configuração
    "get_settings",
    "Config",
    
    # Embeddings
    "get_embedding",
    "get_embedding_model",
    
    # Vector DB
    "search_documents",
    "get_vector_db",
    
    # LLM
    "JuremaLLM",
    "get_llm",
]
