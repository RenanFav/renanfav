"""
Vector Database usando FAISS.

Features:
- Persistência automática
- Operações atômicas
- Suporte a diferentes tipos de índice
- Busca com filtros de score
- Backup automático
"""

import pickle
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any, Optional

import faiss
import numpy as np

from config import get_settings
from embeddings import get_embedding_model
from exceptions import (
    EmptyIndexError,
    IndexCorruptedError,
    IndexNotFoundError,
    VectorDBError,
)
from logger import get_logger, log_operation, log_performance

logger = get_logger(__name__)


@dataclass
class Document:
    """Representa um documento no banco vetorial."""
    
    doc_id: str
    content: str
    source: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Converte para dicionário."""
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "source": self.source,
            "score": self.score,
            "metadata": self.metadata
        }


@dataclass
class IndexStats:
    """Estatísticas do índice."""
    
    total_documents: int
    index_type: str
    dimension: int
    last_updated: Optional[datetime]
    size_bytes: int


class FaissVectorDB:
    """
    Vector Database baseado em FAISS com persistência.
    
    Thread-safe para operações básicas.
    """
    
    INDEX_FILE = "faiss.index"
    METADATA_FILE = "metadata.pkl"
    MAPPINGS_FILE = "mappings.pkl"
    BACKUP_SUFFIX = ".backup"
    
    def __init__(self, index_path: Optional[Path] = None):
        """
        Inicializa o banco vetorial.
        
        Args:
            index_path: Caminho para persistência (usa config se não especificado)
        """
        self._settings = get_settings().faiss
        self._rag_settings = get_settings().rag
        
        self._index_path = Path(index_path or self._settings.index_path)
        self._lock = Lock()
        
        # Estado interno
        self._index: Optional[faiss.Index] = None
        self._metadata: dict[str, dict[str, Any]] = {}
        self._id_to_index: dict[str, int] = {}
        self._index_to_id: dict[int, str] = {}
        self._next_index_pos: int = 0
        self._last_updated: Optional[datetime] = None
        
        # Obter dimensão do modelo de embeddings
        self._dimension = get_embedding_model().dimension
        
        # Criar diretório e carregar índice
        self._index_path.mkdir(parents=True, exist_ok=True)
        self._load_or_create_index()
    
    def _get_file_path(self, filename: str) -> Path:
        """Retorna caminho completo para um arquivo."""
        return self._index_path / filename
    
    def _create_index(self) -> faiss.Index:
        """Cria um novo índice FAISS."""
        index_type = self._settings.index_type
        
        if index_type == "IndexFlatL2":
            return faiss.IndexFlatL2(self._dimension)
        elif index_type == "IndexFlatIP":
            return faiss.IndexFlatIP(self._dimension)
        elif index_type == "IndexHNSWFlat":
            # HNSW é mais rápido para buscas em datasets grandes
            index = faiss.IndexHNSWFlat(self._dimension, 32)
            index.hnsw.efConstruction = 40
            return index
        else:
            logger.warning(f"Tipo de índice desconhecido: {index_type}. Usando IndexFlatL2.")
            return faiss.IndexFlatL2(self._dimension)
    
    def _load_or_create_index(self) -> None:
        """Carrega índice existente ou cria novo."""
        index_file = self._get_file_path(self.INDEX_FILE)
        metadata_file = self._get_file_path(self.METADATA_FILE)
        mappings_file = self._get_file_path(self.MAPPINGS_FILE)
        
        if all(f.exists() for f in [index_file, metadata_file, mappings_file]):
            try:
                with log_operation(logger, "carregar_indice_faiss"):
                    self._index = faiss.read_index(str(index_file))
                    
                    with open(metadata_file, 'rb') as f:
                        self._metadata = pickle.load(f)
                    
                    with open(mappings_file, 'rb') as f:
                        mappings = pickle.load(f)
                        self._id_to_index = mappings['id_to_index']
                        self._index_to_id = mappings['index_to_id']
                        self._next_index_pos = mappings['next_index_pos']
                        self._last_updated = mappings.get('last_updated')
                    
                    logger.info(f"Índice carregado: {self._index.ntotal} vetores")
                    return
                    
            except Exception as e:
                logger.error(f"Erro ao carregar índice: {e}")
                # Tentar restaurar backup
                if self._restore_from_backup():
                    return
                raise IndexCorruptedError(str(self._index_path), cause=e)
        
        # Criar novo índice
        with log_operation(logger, "criar_novo_indice_faiss"):
            self._index = self._create_index()
            logger.info(f"Novo índice criado: {self._settings.index_type}")
    
    def _save_index(self) -> None:
        """Salva índice e metadados no disco."""
        try:
            # Criar backup antes de salvar
            self._create_backup()
            
            index_file = self._get_file_path(self.INDEX_FILE)
            metadata_file = self._get_file_path(self.METADATA_FILE)
            mappings_file = self._get_file_path(self.MAPPINGS_FILE)
            
            # Salvar índice FAISS
            faiss.write_index(self._index, str(index_file))
            
            # Salvar metadados
            with open(metadata_file, 'wb') as f:
                pickle.dump(self._metadata, f)
            
            # Salvar mapeamentos
            self._last_updated = datetime.now()
            mappings = {
                'id_to_index': self._id_to_index,
                'index_to_id': self._index_to_id,
                'next_index_pos': self._next_index_pos,
                'last_updated': self._last_updated
            }
            with open(mappings_file, 'wb') as f:
                pickle.dump(mappings, f)
            
            logger.debug(f"Índice salvo: {self._index.ntotal} vetores")
            
        except Exception as e:
            logger.error(f"Erro ao salvar índice: {e}")
            raise VectorDBError("Falha ao salvar índice", cause=e)
    
    def _create_backup(self) -> None:
        """Cria backup dos arquivos do índice."""
        for filename in [self.INDEX_FILE, self.METADATA_FILE, self.MAPPINGS_FILE]:
            src = self._get_file_path(filename)
            dst = self._get_file_path(filename + self.BACKUP_SUFFIX)
            if src.exists():
                shutil.copy2(src, dst)
    
    def _restore_from_backup(self) -> bool:
        """Tenta restaurar índice do backup."""
        logger.warning("Tentando restaurar do backup...")
        
        try:
            for filename in [self.INDEX_FILE, self.METADATA_FILE, self.MAPPINGS_FILE]:
                backup = self._get_file_path(filename + self.BACKUP_SUFFIX)
                target = self._get_file_path(filename)
                if backup.exists():
                    shutil.copy2(backup, target)
                else:
                    return False
            
            # Recarregar
            self._load_or_create_index()
            logger.info("Índice restaurado do backup com sucesso")
            return True
            
        except Exception as e:
            logger.error(f"Falha ao restaurar do backup: {e}")
            return False
    
    @log_performance(logger, "upsert_document")
    def upsert(
        self,
        doc_id: str,
        vector: list[float],
        content: str,
        source: str,
        metadata: Optional[dict[str, Any]] = None
    ) -> None:
        """
        Insere ou atualiza um documento.
        
        Args:
            doc_id: Identificador único do documento
            vector: Vetor de embedding
            content: Conteúdo textual
            source: Fonte/origem do documento
            metadata: Metadados adicionais
        """
        with self._lock:
            vector_np = np.array([vector], dtype=np.float32)
            
            if doc_id in self._id_to_index:
                # Atualizar metadados (FAISS não suporta update de vetores diretamente)
                logger.debug(f"Atualizando metadados: {doc_id}")
            else:
                # Inserir novo
                self._index.add(vector_np)
                index_pos = self._next_index_pos
                
                self._id_to_index[doc_id] = index_pos
                self._index_to_id[index_pos] = doc_id
                self._next_index_pos += 1
            
            # Salvar/atualizar metadados
            self._metadata[doc_id] = {
                "content": content,
                "source": source,
                "metadata": metadata or {}
            }
            
            self._save_index()
    
    def upsert_batch(
        self,
        documents: list[tuple[str, list[float], str, str, Optional[dict]]]
    ) -> int:
        """
        Insere múltiplos documentos em batch.
        
        Args:
            documents: Lista de tuplas (doc_id, vector, content, source, metadata)
        
        Returns:
            Número de documentos inseridos
        """
        with self._lock:
            new_docs = []
            
            for doc_id, vector, content, source, metadata in documents:
                if doc_id not in self._id_to_index:
                    new_docs.append((doc_id, vector, content, source, metadata))
                else:
                    # Atualizar apenas metadados
                    self._metadata[doc_id] = {
                        "content": content,
                        "source": source,
                        "metadata": metadata or {}
                    }
            
            if new_docs:
                # Inserir novos em batch
                vectors = np.array([d[1] for d in new_docs], dtype=np.float32)
                self._index.add(vectors)
                
                for doc_id, _, content, source, metadata in new_docs:
                    index_pos = self._next_index_pos
                    self._id_to_index[doc_id] = index_pos
                    self._index_to_id[index_pos] = doc_id
                    self._metadata[doc_id] = {
                        "content": content,
                        "source": source,
                        "metadata": metadata or {}
                    }
                    self._next_index_pos += 1
            
            self._save_index()
            logger.info(f"Batch insert: {len(new_docs)} novos, {len(documents) - len(new_docs)} atualizados")
            
            return len(new_docs)
    
    @log_performance(logger, "search_documents")
    def search(
        self,
        query_text: str,
        limit: Optional[int] = None,
        min_score: Optional[float] = None
    ) -> list[Document]:
        """
        Busca documentos similares.
        
        Args:
            query_text: Texto da consulta
            limit: Número máximo de resultados
            min_score: Score mínimo de relevância
        
        Returns:
            Lista de Document ordenados por relevância
        
        Raises:
            EmptyIndexError: Se o índice estiver vazio
        """
        if self._index.ntotal == 0:
            raise EmptyIndexError()
        
        limit = limit or self._rag_settings.top_k
        min_score = min_score if min_score is not None else self._rag_settings.min_score
        
        # Gerar embedding da query
        query_vector = get_embedding_model().get_embedding(query_text)
        query_np = np.array([query_vector], dtype=np.float32)
        
        # Buscar
        k = min(limit, self._index.ntotal)
        distances, indices = self._index.search(query_np, k)
        
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            
            doc_id = self._index_to_id.get(idx)
            if not doc_id:
                continue
            
            doc_data = self._metadata.get(doc_id, {})
            
            # Converter distância para score de similaridade
            # L2: menor distância = maior similaridade
            score = 1.0 / (1.0 + float(distance))
            
            if score < min_score:
                continue
            
            results.append(Document(
                doc_id=doc_id,
                content=doc_data.get("content", ""),
                source=doc_data.get("source", "Desconhecido"),
                score=score,
                metadata=doc_data.get("metadata", {})
            ))
        
        return results
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """
        Recupera um documento pelo ID.
        
        Args:
            doc_id: Identificador do documento
        
        Returns:
            Document ou None se não encontrado
        """
        if doc_id not in self._metadata:
            return None
        
        doc_data = self._metadata[doc_id]
        return Document(
            doc_id=doc_id,
            content=doc_data.get("content", ""),
            source=doc_data.get("source", "Desconhecido"),
            metadata=doc_data.get("metadata", {})
        )
    
    def delete(self, doc_id: str) -> bool:
        """
        Remove um documento (marca como deletado).
        
        Nota: FAISS não suporta deleção real. O documento é removido dos metadados
        mas o vetor permanece no índice até rebuild.
        
        Args:
            doc_id: Identificador do documento
        
        Returns:
            True se removido, False se não existia
        """
        with self._lock:
            if doc_id not in self._id_to_index:
                return False
            
            # Remover dos mapeamentos e metadados
            index_pos = self._id_to_index.pop(doc_id)
            self._index_to_id.pop(index_pos, None)
            self._metadata.pop(doc_id, None)
            
            self._save_index()
            logger.info(f"Documento removido: {doc_id}")
            return True
    
    def rebuild_index(self) -> None:
        """
        Reconstrói o índice removendo entradas deletadas.
        
        Útil após muitas deleções para recuperar espaço.
        """
        with self._lock:
            with log_operation(logger, "rebuild_index", total_before=self._index.ntotal):
                # Coletar todos os documentos válidos
                valid_docs = []
                for doc_id, doc_data in self._metadata.items():
                    if doc_id in self._id_to_index:
                        # Precisaríamos do vetor original - seria necessário armazená-lo
                        # Para implementação completa, armazenar vetores ou re-gerar embeddings
                        pass
                
                logger.warning("Rebuild completo requer re-embedding. Considere backup e re-ingestão.")
    
    def get_stats(self) -> IndexStats:
        """Retorna estatísticas do índice."""
        index_file = self._get_file_path(self.INDEX_FILE)
        size_bytes = index_file.stat().st_size if index_file.exists() else 0
        
        return IndexStats(
            total_documents=self._index.ntotal,
            index_type=self._settings.index_type,
            dimension=self._dimension,
            last_updated=self._last_updated,
            size_bytes=size_bytes
        )
    
    def clear(self) -> None:
        """Limpa todo o índice."""
        with self._lock:
            self._index = self._create_index()
            self._metadata.clear()
            self._id_to_index.clear()
            self._index_to_id.clear()
            self._next_index_pos = 0
            self._save_index()
            logger.info("Índice limpo")


# Instância global
_vector_db: Optional[FaissVectorDB] = None


def get_vector_db() -> FaissVectorDB:
    """Retorna instância singleton do banco vetorial."""
    global _vector_db
    if _vector_db is None:
        _vector_db = FaissVectorDB()
    return _vector_db


# Funções de compatibilidade
def search_documents(query_text: str, limit: int = 5) -> list[dict[str, Any]]:
    """
    Busca documentos (compatibilidade com código antigo).
    
    Returns:
        Lista de dicionários com resultados
    """
    docs = get_vector_db().search(query_text, limit=limit)
    return [doc.to_dict() for doc in docs]


def upsert_document(
    doc_id: str,
    vector: list[float],
    content: str,
    source: str,
    metadata: Optional[dict] = None
) -> None:
    """Insere documento (compatibilidade)."""
    get_vector_db().upsert(doc_id, vector, content, source, metadata)


def ensure_collection_exists(dimension: Optional[int] = None) -> None:
    """Garante que o índice existe (compatibilidade)."""
    _ = get_vector_db()
    logger.info("Índice FAISS pronto")
