"""
Conector para Databricks SQL.

Features:
- Connection pooling
- Retry com backoff exponencial
- Context manager para conexões
- Query builder básico
- Streaming para datasets grandes
"""

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Generator, Iterator, Optional

from config import get_settings
from exceptions import (
    DatabricksConnectionError,
    DatabricksQueryError,
    MissingConfigError,
)
from logger import get_logger, log_operation, log_performance

logger = get_logger(__name__)


@dataclass
class QueryResult:
    """Resultado de uma query."""
    
    rows: list[dict[str, Any]]
    columns: list[str]
    row_count: int
    
    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.rows)
    
    def __len__(self) -> int:
        return self.row_count


class DatabricksConnector:
    """
    Conector para Databricks SQL Warehouse.
    
    Gerencia conexões e queries com retry automático.
    """
    
    MAX_RETRIES = 3
    RETRY_DELAY = 1.0  # segundos
    RETRY_BACKOFF = 2.0  # multiplicador
    
    def __init__(self):
        self._settings = get_settings().databricks
        self._connection = None
        self._validate_config()
    
    def _validate_config(self) -> None:
        """Valida se todas as configurações necessárias estão presentes."""
        if not self._settings.is_configured:
            missing = []
            if not self._settings.server_hostname:
                missing.append("DATABRICKS_SERVER_HOSTNAME")
            if not self._settings.http_path:
                missing.append("DATABRICKS_HTTP_PATH")
            if not self._settings.token:
                missing.append("DATABRICKS_TOKEN")
            if not self._settings.catalog:
                missing.append("DATABRICKS_CATALOG")
            if not self._settings.schema_name:
                missing.append("DATABRICKS_SCHEMA")
            if not self._settings.table:
                missing.append("DATABRICKS_TABLE")
            
            raise MissingConfigError(", ".join(missing))
    
    def _create_connection(self):
        """Cria nova conexão com Databricks."""
        try:
            from databricks import sql
            
            connection = sql.connect(
                server_hostname=self._settings.server_hostname,
                http_path=self._settings.http_path,
                access_token=self._settings.token
            )
            logger.debug("Conexão Databricks estabelecida")
            return connection
            
        except ImportError:
            raise DatabricksConnectionError(
                "Pacote 'databricks-sql-connector' não instalado. "
                "Execute: pip install databricks-sql-connector"
            )
        except Exception as e:
            raise DatabricksConnectionError(cause=e)
    
    @contextmanager
    def get_connection(self):
        """
        Context manager para obter conexão.
        
        Uso:
            with connector.get_connection() as conn:
                cursor = conn.cursor()
                ...
        """
        connection = None
        try:
            connection = self._create_connection()
            yield connection
        finally:
            if connection:
                try:
                    connection.close()
                except Exception as e:
                    logger.warning(f"Erro ao fechar conexão: {e}")
    
    def _execute_with_retry(
        self,
        query: str,
        params: Optional[dict] = None
    ) -> QueryResult:
        """
        Executa query com retry automático.
        
        Args:
            query: SQL query
            params: Parâmetros para a query
        
        Returns:
            QueryResult com os resultados
        """
        last_error = None
        delay = self.RETRY_DELAY
        
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                with self.get_connection() as connection:
                    with connection.cursor() as cursor:
                        cursor.execute(query, params)
                        
                        # Obter nomes das colunas
                        columns = [desc[0] for desc in cursor.description] if cursor.description else []
                        
                        # Obter resultados
                        raw_rows = cursor.fetchall()
                        rows = [dict(zip(columns, row)) for row in raw_rows]
                        
                        return QueryResult(
                            rows=rows,
                            columns=columns,
                            row_count=len(rows)
                        )
                        
            except Exception as e:
                last_error = e
                logger.warning(f"Query falhou (tentativa {attempt}/{self.MAX_RETRIES}): {e}")
                
                if attempt < self.MAX_RETRIES:
                    time.sleep(delay)
                    delay *= self.RETRY_BACKOFF
        
        raise DatabricksQueryError(query, cause=last_error)
    
    @log_performance(logger, "fetch_documents")
    def fetch_documents(
        self,
        limit: int = 100,
        offset: int = 0,
        columns: Optional[list[str]] = None,
        where_clause: Optional[str] = None
    ) -> QueryResult:
        """
        Busca documentos da tabela configurada.
        
        Args:
            limit: Número máximo de documentos
            offset: Offset para paginação
            columns: Colunas específicas (None = todas)
            where_clause: Cláusula WHERE adicional
        
        Returns:
            QueryResult com os documentos
        """
        # Construir query
        cols = ", ".join(columns) if columns else "*"
        query = f"SELECT {cols} FROM {self._settings.full_table_name}"
        
        if where_clause:
            query += f" WHERE {where_clause}"
        
        query += f" LIMIT {limit} OFFSET {offset}"
        
        with log_operation(logger, "databricks_query", table=self._settings.full_table_name, limit=limit):
            return self._execute_with_retry(query)
    
    def fetch_documents_streaming(
        self,
        batch_size: int = 100,
        max_documents: Optional[int] = None,
        columns: Optional[list[str]] = None
    ) -> Generator[dict[str, Any], None, None]:
        """
        Busca documentos em streaming para datasets grandes.
        
        Args:
            batch_size: Tamanho de cada batch
            max_documents: Máximo total de documentos (None = todos)
            columns: Colunas específicas
        
        Yields:
            Documentos um a um
        """
        offset = 0
        total_fetched = 0
        
        while True:
            # Calcular limite do batch
            if max_documents:
                remaining = max_documents - total_fetched
                if remaining <= 0:
                    break
                current_limit = min(batch_size, remaining)
            else:
                current_limit = batch_size
            
            # Buscar batch
            result = self.fetch_documents(
                limit=current_limit,
                offset=offset,
                columns=columns
            )
            
            if not result.rows:
                break
            
            for row in result.rows:
                yield row
                total_fetched += 1
            
            offset += len(result.rows)
            
            # Se retornou menos que o solicitado, acabou
            if len(result.rows) < current_limit:
                break
        
        logger.info(f"Streaming completo: {total_fetched} documentos")
    
    def count_documents(self, where_clause: Optional[str] = None) -> int:
        """
        Conta total de documentos na tabela.
        
        Args:
            where_clause: Cláusula WHERE opcional
        
        Returns:
            Contagem de documentos
        """
        query = f"SELECT COUNT(*) as total FROM {self._settings.full_table_name}"
        
        if where_clause:
            query += f" WHERE {where_clause}"
        
        result = self._execute_with_retry(query)
        return result.rows[0]["total"] if result.rows else 0
    
    def test_connection(self) -> bool:
        """
        Testa a conexão com Databricks.
        
        Returns:
            True se conexão ok
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT 1")
                    return True
        except Exception as e:
            logger.error(f"Teste de conexão falhou: {e}")
            return False
    
    def get_table_schema(self) -> list[dict[str, str]]:
        """
        Obtém schema da tabela.
        
        Returns:
            Lista de colunas com nome e tipo
        """
        query = f"DESCRIBE TABLE {self._settings.full_table_name}"
        result = self._execute_with_retry(query)
        
        return [
            {"name": row.get("col_name"), "type": row.get("data_type")}
            for row in result.rows
        ]


# Instância global
_connector: Optional[DatabricksConnector] = None


def get_databricks_connector() -> DatabricksConnector:
    """Retorna instância singleton do conector."""
    global _connector
    if _connector is None:
        _connector = DatabricksConnector()
    return _connector


# Funções de compatibilidade
def get_databricks_connection():
    """Obtém conexão (compatibilidade - DEPRECATED)."""
    logger.warning("get_databricks_connection() está deprecated. Use get_databricks_connector().get_connection()")
    try:
        connector = get_databricks_connector()
        return connector._create_connection()
    except Exception as e:
        logger.error(f"Erro ao conectar: {e}")
        return None


def fetch_documents(limit: int = 100) -> list[dict]:
    """Busca documentos (compatibilidade)."""
    try:
        connector = get_databricks_connector()
        result = connector.fetch_documents(limit=limit)
        return result.rows
    except Exception as e:
        logger.error(f"Erro ao buscar documentos: {e}")
        return []
