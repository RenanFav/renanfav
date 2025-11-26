"""
Funções utilitárias do Jurema Legal Agent.
"""

import hashlib
import re
import unicodedata
from datetime import datetime
from typing import Any, Optional

from logger import get_logger

logger = get_logger(__name__)


def normalize_text(text: str) -> str:
    """
    Normaliza texto removendo acentos e caracteres especiais.
    
    Args:
        text: Texto a normalizar
    
    Returns:
        Texto normalizado
    """
    # Remover acentos
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    
    # Converter para minúsculas
    text = text.lower()
    
    # Remover caracteres especiais (manter apenas letras, números e espaços)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Normalizar espaços
    text = ' '.join(text.split())
    
    return text


def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
    """
    Trunca texto mantendo palavras completas.
    
    Args:
        text: Texto a truncar
        max_length: Comprimento máximo
        suffix: Sufixo a adicionar se truncado
    
    Returns:
        Texto truncado
    """
    if len(text) <= max_length:
        return text
    
    # Truncar no último espaço antes do limite
    truncated = text[:max_length - len(suffix)]
    last_space = truncated.rfind(' ')
    
    if last_space > 0:
        truncated = truncated[:last_space]
    
    return truncated + suffix


def generate_doc_id(content: str, source: str) -> str:
    """
    Gera ID único para documento baseado no conteúdo.
    
    Args:
        content: Conteúdo do documento
        source: Fonte do documento
    
    Returns:
        ID único (hash MD5)
    """
    combined = f"{source}:{content[:1000]}"
    return hashlib.md5(combined.encode()).hexdigest()


def extract_process_number(text: str) -> Optional[str]:
    """
    Extrai número de processo do texto.
    
    Formatos suportados:
    - NNNNNNN-NN.NNNN.N.NN.NNNN (CNJ)
    - Variações com pontos e hífens
    
    Args:
        text: Texto a analisar
    
    Returns:
        Número do processo ou None
    """
    # Padrão CNJ: 0000000-00.0000.0.00.0000
    cnj_pattern = r'\d{7}-?\d{2}\.?\d{4}\.?\d\.?\d{2}\.?\d{4}'
    
    match = re.search(cnj_pattern, text)
    if match:
        # Normalizar formato
        number = re.sub(r'[^\d]', '', match.group())
        if len(number) == 20:
            return f"{number[:7]}-{number[7:9]}.{number[9:13]}.{number[13]}.{number[14:16]}.{number[16:]}"
    
    return None


def extract_date(text: str) -> Optional[datetime]:
    """
    Extrai data do texto.
    
    Formatos suportados:
    - DD/MM/YYYY
    - DD-MM-YYYY
    - YYYY-MM-DD
    
    Args:
        text: Texto a analisar
    
    Returns:
        datetime ou None
    """
    patterns = [
        (r'\d{2}/\d{2}/\d{4}', '%d/%m/%Y'),
        (r'\d{2}-\d{2}-\d{4}', '%d-%m-%Y'),
        (r'\d{4}-\d{2}-\d{2}', '%Y-%m-%d'),
    ]
    
    for pattern, date_format in patterns:
        match = re.search(pattern, text)
        if match:
            try:
                return datetime.strptime(match.group(), date_format)
            except ValueError:
                continue
    
    return None


def format_currency(value: float) -> str:
    """
    Formata valor monetário em Real brasileiro.
    
    Args:
        value: Valor numérico
    
    Returns:
        String formatada (ex: "R$ 1.234,56")
    """
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def clean_html(text: str) -> str:
    """
    Remove tags HTML do texto.
    
    Args:
        text: Texto com possível HTML
    
    Returns:
        Texto limpo
    """
    # Remover tags HTML
    clean = re.sub(r'<[^>]+>', '', text)
    
    # Decodificar entidades HTML comuns
    entities = {
        '&nbsp;': ' ',
        '&amp;': '&',
        '&lt;': '<',
        '&gt;': '>',
        '&quot;': '"',
        '&#39;': "'",
    }
    
    for entity, char in entities.items():
        clean = clean.replace(entity, char)
    
    return clean


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    separator: str = "\n"
) -> list[str]:
    """
    Divide texto em chunks com overlap.
    
    Args:
        text: Texto a dividir
        chunk_size: Tamanho aproximado de cada chunk
        overlap: Sobreposição entre chunks
        separator: Separador preferido para divisão
    
    Returns:
        Lista de chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        # Determinar fim do chunk
        end = start + chunk_size
        
        if end < len(text):
            # Tentar encontrar separador
            sep_pos = text.rfind(separator, start, end)
            if sep_pos > start:
                end = sep_pos + len(separator)
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        # Próximo início com overlap
        start = end - overlap if end < len(text) else len(text)
    
    return chunks


def estimate_tokens(text: str) -> int:
    """
    Estima número de tokens (aproximado).
    
    Usa heurística: ~4 caracteres por token em português.
    
    Args:
        text: Texto a analisar
    
    Returns:
        Estimativa de tokens
    """
    # Heurística simples
    return len(text) // 4


def format_docs_for_context(documents: list[dict]) -> str:
    """
    Formata documentos para contexto (compatibilidade).
    
    Args:
        documents: Lista de documentos
    
    Returns:
        String formatada
    """
    from prompts import format_documents_for_context
    return format_documents_for_context(documents)


def safe_get(data: dict, *keys: str, default: Any = None) -> Any:
    """
    Obtém valor aninhado de dicionário de forma segura.
    
    Args:
        data: Dicionário
        *keys: Chaves aninhadas
        default: Valor padrão se não encontrar
    
    Returns:
        Valor encontrado ou default
    
    Exemplo:
        safe_get({"a": {"b": 1}}, "a", "b") -> 1
        safe_get({"a": 1}, "a", "b", default=0) -> 0
    """
    current = data
    for key in keys:
        if isinstance(current, dict):
            current = current.get(key)
        else:
            return default
        if current is None:
            return default
    return current


def merge_dicts(*dicts: dict) -> dict:
    """
    Mescla múltiplos dicionários (último tem prioridade).
    
    Args:
        *dicts: Dicionários a mesclar
    
    Returns:
        Dicionário mesclado
    """
    result = {}
    for d in dicts:
        if d:
            result.update(d)
    return result
