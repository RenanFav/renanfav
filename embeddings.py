"""
Módulo de geração de embeddings do Jurema Legal Agent.

Features:
- Lazy loading do modelo
- Cache LRU para embeddings repetidos
- Batch processing para múltiplos textos
- Normalização opcional
"""

import hashlib
from functools import lru_cache
from typing import Optional, Union

import numpy as np

from config import get_settings
from exceptions import EmbeddingGenerationError, ModelLoadError
from logger import get_logger, log_operation, log_performance

logger = get_logger(__name__)


class EmbeddingModel:
    """
    Gerenciador do modelo de embeddings.
    
    Implementa lazy loading e cache para otimização.
    """
    
    def __init__(self):
        self._model = None
        self._settings = get_settings().embedding
        self._cache: dict[str, list[float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
    
    @property
    def model(self):
        """Lazy loading do modelo."""
        if self._model is None:
            self._load_model()
        return self._model
    
    def _load_model(self) -> None:
        """Carrega o modelo de embeddings."""
        try:
            from sentence_transformers import SentenceTransformer
            
            with log_operation(logger, "carregar_modelo_embedding", model=self._settings.model_name):
                self._model = SentenceTransformer(
                    self._settings.model_name,
                    trust_remote_code=True
                )
                
                # Verificar dimensão
                test_embedding = self._model.encode("test")
                actual_dim = len(test_embedding)
                
                if actual_dim != self._settings.dimension:
                    logger.warning(
                        f"Dimensão do modelo ({actual_dim}) difere da configurada "
                        f"({self._settings.dimension}). Usando dimensão real."
                    )
                    # Atualizar configuração em runtime
                    self._settings.dimension = actual_dim
                
                logger.info(f"Modelo carregado: {self._settings.model_name} (dim={actual_dim})")
                
        except Exception as e:
            raise ModelLoadError(self._settings.model_name, cause=e)
    
    def _get_cache_key(self, text: str) -> str:
        """Gera chave de cache para um texto."""
        return hashlib.md5(text.encode()).hexdigest()
    
    @log_performance(logger, "generate_embedding")
    def get_embedding(
        self,
        text: str,
        normalize: bool = True,
        use_cache: bool = True
    ) -> list[float]:
        """
        Gera embedding para um texto.
        
        Args:
            text: Texto para gerar embedding
            normalize: Se deve normalizar o vetor (L2 norm)
            use_cache: Se deve usar cache
        
        Returns:
            Lista de floats representando o embedding
        
        Raises:
            EmbeddingGenerationError: Se falhar ao gerar embedding
        """
        if not text or not text.strip():
            raise EmbeddingGenerationError("Texto vazio")
        
        # Verificar cache
        if use_cache:
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                self._cache_hits += 1
                logger.debug(f"Cache hit (total: {self._cache_hits})")
                return self._cache[cache_key]
            self._cache_misses += 1
        
        try:
            embedding = self.model.encode(
                text,
                normalize_embeddings=normalize,
                show_progress_bar=False
            )
            
            result = embedding.tolist()
            
            # Armazenar no cache
            if use_cache and len(self._cache) < self._settings.cache_size:
                self._cache[cache_key] = result
            
            return result
            
        except Exception as e:
            raise EmbeddingGenerationError(text, cause=e)
    
    @log_performance(logger, "batch_embeddings")
    def get_embeddings_batch(
        self,
        texts: list[str],
        normalize: bool = True,
        show_progress: bool = False
    ) -> list[list[float]]:
        """
        Gera embeddings para múltiplos textos em batch.
        
        Args:
            texts: Lista de textos
            normalize: Se deve normalizar os vetores
            show_progress: Se deve mostrar barra de progresso
        
        Returns:
            Lista de embeddings
        """
        if not texts:
            return []
        
        # Filtrar textos vazios
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise EmbeddingGenerationError("Todos os textos estão vazios")
        
        try:
            embeddings = self.model.encode(
                valid_texts,
                batch_size=self._settings.batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=show_progress
            )
            
            return [emb.tolist() for emb in embeddings]
            
        except Exception as e:
            raise EmbeddingGenerationError(f"Batch de {len(texts)} textos", cause=e)
    
    def clear_cache(self) -> None:
        """Limpa o cache de embeddings."""
        self._cache.clear()
        logger.info("Cache de embeddings limpo")
    
    def get_cache_stats(self) -> dict:
        """Retorna estatísticas do cache."""
        total = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total * 100) if total > 0 else 0
        
        return {
            "size": len(self._cache),
            "max_size": self._settings.cache_size,
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "hit_rate": f"{hit_rate:.1f}%"
        }
    
    @property
    def dimension(self) -> int:
        """Retorna a dimensão dos embeddings."""
        # Forçar carregamento do modelo para obter dimensão real
        _ = self.model
        return self._settings.dimension


# Instância global (singleton)
_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    """
    Retorna instância singleton do modelo de embeddings.
    
    Returns:
        EmbeddingModel configurado
    """
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model


# Funções de conveniência para compatibilidade
def get_embedding(text: str) -> list[float]:
    """
    Gera embedding para um texto (função de compatibilidade).
    
    Args:
        text: Texto para gerar embedding
    
    Returns:
        Lista de floats representando o embedding
    """
    return get_embedding_model().get_embedding(text)


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Gera embeddings para múltiplos textos (função de compatibilidade).
    
    Args:
        texts: Lista de textos
    
    Returns:
        Lista de embeddings
    """
    return get_embedding_model().get_embeddings_batch(texts)
