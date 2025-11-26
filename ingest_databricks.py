#!/usr/bin/env python3
"""
Script de ingestão de documentos do Databricks para o FAISS.

Features:
- Processamento em batch
- Progress bar
- Resumo de execução
- Tratamento robusto de erros
- Suporte a múltiplas fontes de dados

Uso:
    python ingest_databricks.py --limit 100
    python ingest_databricks.py --batch-size 50 --limit 500
    python ingest_databricks.py --dry-run
"""

import argparse
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import get_settings
from databricks_connector import get_databricks_connector
from embeddings import get_embedding_model
from exceptions import (
    DatabricksConnectionError,
    DocumentParseError,
    EmptyDocumentError,
    IngestionError,
)
from logger import get_logger, log_operation
from utils import generate_doc_id, truncate_text
from vector_db import get_vector_db

logger = get_logger(__name__)


@dataclass
class IngestionStats:
    """Estatísticas de ingestão."""
    
    total_processed: int = 0
    success_count: int = 0
    error_count: int = 0
    skipped_count: int = 0
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    errors: list[str] = field(default_factory=list)
    
    @property
    def duration_seconds(self) -> float:
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()
    
    @property
    def success_rate(self) -> float:
        if self.total_processed == 0:
            return 0
        return (self.success_count / self.total_processed) * 100
    
    @property
    def docs_per_second(self) -> float:
        if self.duration_seconds == 0:
            return 0
        return self.success_count / self.duration_seconds
    
    def complete(self) -> None:
        self.end_time = datetime.now()
    
    def to_report(self) -> str:
        """Gera relatório formatado."""
        return f"""
{'='*60}
RELATÓRIO DE INGESTÃO
{'='*60}

📊 ESTATÍSTICAS:
   • Total processado: {self.total_processed}
   • Sucesso: {self.success_count} ({self.success_rate:.1f}%)
   • Erros: {self.error_count}
   • Ignorados: {self.skipped_count}

⏱️ PERFORMANCE:
   • Duração: {self.duration_seconds:.1f}s
   • Taxa: {self.docs_per_second:.2f} docs/s

{'❌ ERROS:' if self.errors else ''}
{chr(10).join(f'   • {e}' for e in self.errors[:10])}
{'   ... e mais ' + str(len(self.errors) - 10) + ' erros' if len(self.errors) > 10 else ''}

{'='*60}
"""


class DocumentIngester:
    """
    Gerencia a ingestão de documentos para o banco vetorial.
    """
    
    # Mapeamento de campos esperados
    CONTENT_FIELDS = ['content', 'text', 'conteudo', 'texto', 'body']
    SOURCE_FIELDS = ['source', 'filename', 'fonte', 'arquivo', 'origin']
    ID_FIELDS = ['id', 'doc_id', 'document_id', 'uuid']
    
    def __init__(
        self,
        batch_size: int = 32,
        content_field: Optional[str] = None,
        source_field: Optional[str] = None,
        id_field: Optional[str] = None
    ):
        """
        Inicializa o ingester.
        
        Args:
            batch_size: Tamanho do batch para processamento
            content_field: Nome do campo de conteúdo (auto-detecta se None)
            source_field: Nome do campo de fonte
            id_field: Nome do campo de ID
        """
        self.batch_size = batch_size
        self.content_field = content_field
        self.source_field = source_field
        self.id_field = id_field
        
        self._settings = get_settings()
        self._embedding_model = get_embedding_model()
        self._vector_db = get_vector_db()
        self._connector = None
        self._stats = IngestionStats()
    
    @property
    def connector(self):
        """Lazy loading do conector."""
        if self._connector is None:
            self._connector = get_databricks_connector()
        return self._connector
    
    def _detect_field(self, doc: dict, candidates: list[str]) -> Optional[str]:
        """Detecta qual campo usar baseado em candidatos."""
        for field in candidates:
            if field in doc and doc[field]:
                return field
        return None
    
    def _extract_document_data(self, doc: dict, index: int) -> tuple[str, str, str, dict]:
        """
        Extrai dados do documento.
        
        Args:
            doc: Documento raw
            index: Índice para fallback de ID
        
        Returns:
            Tupla (doc_id, content, source, metadata)
        
        Raises:
            EmptyDocumentError: Se documento não tiver conteúdo
        """
        # Detectar campos se não especificados
        content_field = self.content_field or self._detect_field(doc, self.CONTENT_FIELDS)
        source_field = self.source_field or self._detect_field(doc, self.SOURCE_FIELDS)
        id_field = self.id_field or self._detect_field(doc, self.ID_FIELDS)
        
        # Extrair conteúdo
        content = doc.get(content_field, '') if content_field else ''
        if not content or not content.strip():
            raise EmptyDocumentError(f"doc_{index}")
        
        # Extrair fonte
        source = doc.get(source_field, 'Databricks') if source_field else 'Databricks'
        
        # Extrair ou gerar ID
        if id_field and doc.get(id_field):
            doc_id = str(doc[id_field])
        else:
            doc_id = generate_doc_id(content, source)
        
        # Coletar metadados (campos não usados)
        used_fields = {content_field, source_field, id_field}
        metadata = {k: v for k, v in doc.items() if k not in used_fields}
        
        return doc_id, content, source, metadata
    
    def _process_batch(self, documents: list[dict], start_index: int) -> None:
        """Processa um batch de documentos."""
        batch_data = []
        
        for i, doc in enumerate(documents):
            global_index = start_index + i
            
            try:
                doc_id, content, source, metadata = self._extract_document_data(doc, global_index)
                
                # Gerar embedding
                vector = self._embedding_model.get_embedding(content)
                
                batch_data.append((doc_id, vector, content, source, metadata))
                
            except EmptyDocumentError as e:
                logger.warning(f"Documento {global_index} vazio: {e}")
                self._stats.skipped_count += 1
                
            except Exception as e:
                logger.error(f"Erro no documento {global_index}: {e}")
                self._stats.error_count += 1
                self._stats.errors.append(f"Doc {global_index}: {str(e)[:100]}")
        
        # Inserir batch no vector DB
        if batch_data:
            inserted = self._vector_db.upsert_batch(batch_data)
            self._stats.success_count += inserted
        
        self._stats.total_processed += len(documents)
    
    def ingest_from_databricks(
        self,
        limit: int = 100,
        dry_run: bool = False
    ) -> IngestionStats:
        """
        Ingere documentos do Databricks.
        
        Args:
            limit: Número máximo de documentos
            dry_run: Se True, apenas simula sem inserir
        
        Returns:
            Estatísticas de ingestão
        """
        self._stats = IngestionStats()
        
        with log_operation(logger, "ingestao_databricks", limit=limit, dry_run=dry_run):
            try:
                # Verificar conexão
                if not self.connector.test_connection():
                    raise DatabricksConnectionError("Não foi possível conectar ao Databricks")
                
                # Contar total
                total = self.connector.count_documents()
                effective_limit = min(limit, total)
                logger.info(f"Total na tabela: {total}, processando: {effective_limit}")
                
                if dry_run:
                    logger.info("Modo DRY RUN - nenhum documento será inserido")
                
                # Processar em batches
                processed = 0
                batch_num = 0
                
                for doc in self.connector.fetch_documents_streaming(
                    batch_size=self.batch_size,
                    max_documents=effective_limit
                ):
                    # Acumular batch
                    if not hasattr(self, '_current_batch'):
                        self._current_batch = []
                    
                    self._current_batch.append(doc)
                    
                    # Processar quando batch completo
                    if len(self._current_batch) >= self.batch_size:
                        batch_num += 1
                        logger.info(f"Processando batch {batch_num} ({len(self._current_batch)} docs)")
                        
                        if not dry_run:
                            self._process_batch(self._current_batch, processed)
                        else:
                            self._stats.total_processed += len(self._current_batch)
                            self._stats.success_count += len(self._current_batch)
                        
                        processed += len(self._current_batch)
                        self._current_batch = []
                        
                        # Progresso
                        progress = (processed / effective_limit) * 100
                        logger.info(f"Progresso: {progress:.1f}% ({processed}/{effective_limit})")
                
                # Processar batch restante
                if hasattr(self, '_current_batch') and self._current_batch:
                    batch_num += 1
                    logger.info(f"Processando batch final ({len(self._current_batch)} docs)")
                    
                    if not dry_run:
                        self._process_batch(self._current_batch, processed)
                    else:
                        self._stats.total_processed += len(self._current_batch)
                        self._stats.success_count += len(self._current_batch)
                    
                    self._current_batch = []
                
            except Exception as e:
                logger.error(f"Erro fatal na ingestão: {e}")
                self._stats.errors.append(f"Erro fatal: {str(e)}")
            
            finally:
                self._stats.complete()
        
        return self._stats
    
    def ingest_from_list(
        self,
        documents: list[dict],
        dry_run: bool = False
    ) -> IngestionStats:
        """
        Ingere lista de documentos diretamente.
        
        Args:
            documents: Lista de documentos
            dry_run: Se True, apenas simula
        
        Returns:
            Estatísticas de ingestão
        """
        self._stats = IngestionStats()
        
        with log_operation(logger, "ingestao_lista", total=len(documents)):
            try:
                # Processar em batches
                for i in range(0, len(documents), self.batch_size):
                    batch = documents[i:i + self.batch_size]
                    
                    if not dry_run:
                        self._process_batch(batch, i)
                    else:
                        self._stats.total_processed += len(batch)
                        self._stats.success_count += len(batch)
                    
                    # Progresso
                    progress = min(i + self.batch_size, len(documents))
                    logger.info(f"Processado: {progress}/{len(documents)}")
                    
            except Exception as e:
                logger.error(f"Erro na ingestão: {e}")
                self._stats.errors.append(str(e))
            
            finally:
                self._stats.complete()
        
        return self._stats


def main():
    """Função principal CLI."""
    parser = argparse.ArgumentParser(
        description='Ingere documentos do Databricks para o FAISS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python ingest_databricks.py --limit 100
  python ingest_databricks.py --batch-size 50 --limit 500
  python ingest_databricks.py --dry-run --limit 10
        """
    )
    
    parser.add_argument(
        '--limit', '-l',
        type=int,
        default=100,
        help='Número máximo de documentos (padrão: 100)'
    )
    
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=32,
        help='Tamanho do batch (padrão: 32)'
    )
    
    parser.add_argument(
        '--dry-run', '-n',
        action='store_true',
        help='Simula sem inserir documentos'
    )
    
    parser.add_argument(
        '--content-field',
        type=str,
        default=None,
        help='Nome do campo de conteúdo'
    )
    
    parser.add_argument(
        '--source-field',
        type=str,
        default=None,
        help='Nome do campo de fonte'
    )
    
    args = parser.parse_args()
    
    # Banner
    settings = get_settings()
    print(f"""
{'='*60}
INGESTÃO DE DOCUMENTOS - DATABRICKS → FAISS
{'='*60}

Configurações:
  • Databricks: {settings.databricks.server_hostname or 'Não configurado'}
  • Tabela: {settings.databricks.full_table_name if settings.databricks.is_configured else 'N/A'}
  • FAISS: {settings.faiss.index_path}
  • Limite: {args.limit} documentos
  • Batch: {args.batch_size}
  • Dry Run: {'Sim' if args.dry_run else 'Não'}

{'='*60}
""")
    
    # Verificar configuração
    if not settings.databricks.is_configured:
        print("❌ ERRO: Configurações do Databricks não encontradas!")
        print("Configure as variáveis no arquivo .env:")
        print("  - DATABRICKS_SERVER_HOSTNAME")
        print("  - DATABRICKS_HTTP_PATH")
        print("  - DATABRICKS_TOKEN")
        print("  - DATABRICKS_CATALOG")
        print("  - DATABRICKS_SCHEMA")
        print("  - DATABRICKS_TABLE")
        sys.exit(1)
    
    try:
        # Executar ingestão
        ingester = DocumentIngester(
            batch_size=args.batch_size,
            content_field=args.content_field,
            source_field=args.source_field
        )
        
        stats = ingester.ingest_from_databricks(
            limit=args.limit,
            dry_run=args.dry_run
        )
        
        # Relatório
        print(stats.to_report())
        
        # Exit code baseado em sucesso
        if stats.success_count > 0:
            print("✅ Ingestão concluída com sucesso!")
            sys.exit(0)
        else:
            print("⚠️ Nenhum documento foi ingerido")
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n\n⚠️ Ingestão interrompida pelo usuário")
        sys.exit(130)
        
    except Exception as e:
        print(f"\n❌ Erro fatal: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
