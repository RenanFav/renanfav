"""
Lógica do agente RAG do Jurema Legal.

Orquestra o fluxo: Busca → Contexto → LLM → Resposta
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from config import get_settings
from exceptions import (
    JuremaError,
    LLMGenerationError,
    NoRelevantDocumentsError,
    RAGError,
)
from jurema_model import JuremaLLM, get_llm
from logger import get_logger, log_operation
from prompts import (
    TipoAcao,
    build_defense_prompt,
    build_rag_prompt,
    format_documents_for_context,
)
from vector_db import Document, FaissVectorDB, get_vector_db

logger = get_logger(__name__)


class IntentType(Enum):
    """Tipos de intenção detectados."""
    
    CONSULTA = "consulta"
    DEFESA = "defesa"
    ANALISE = "analise"
    RESUMO = "resumo"
    PRECEDENTE = "precedente"
    DESCONHECIDO = "desconhecido"


@dataclass
class AgentResponse:
    """Resposta do agente."""
    
    text: str
    documents_used: list[dict[str, Any]] = field(default_factory=list)
    intent: IntentType = IntentType.DESCONHECIDO
    confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @property
    def has_documents(self) -> bool:
        """Verifica se há documentos na resposta."""
        return len(self.documents_used) > 0


@dataclass
class AgentConfig:
    """Configuração do agente."""
    
    top_k: int = 5
    min_score: float = 0.1
    max_context_length: int = 4000
    require_documents: bool = True


class JuremaAgent:
    """
    Agente RAG do Jurema Legal.
    
    Coordena a busca de documentos e geração de respostas.
    """
    
    # Palavras-chave para detecção de intenção
    DEFENSE_KEYWORDS = [
        "defesa", "contestação", "contestar", "defender",
        "réplica", "impugnação", "recurso", "apelar",
        "elabore", "elaborar", "gere", "gerar", "criar", "crie",
        "redija", "redigir", "escreva", "escrever"
    ]
    
    ANALYSIS_KEYWORDS = [
        "analise", "analisar", "avaliar", "avaliação",
        "examine", "examinar", "verifique", "verificar"
    ]
    
    PRECEDENT_KEYWORDS = [
        "precedente", "jurisprudência", "caso similar",
        "decisões anteriores", "julgados"
    ]
    
    SUMMARY_KEYWORDS = [
        "resumo", "resumir", "sintetizar", "síntese",
        "principais pontos"
    ]
    
    def __init__(
        self,
        vector_db: Optional[FaissVectorDB] = None,
        llm: Optional[JuremaLLM] = None,
        config: Optional[AgentConfig] = None
    ):
        """
        Inicializa o agente.
        
        Args:
            vector_db: Banco vetorial (usa global se None)
            llm: Modelo LLM (usa global se None)
            config: Configuração do agente
        """
        self._vector_db = vector_db
        self._llm = llm
        self._config = config or AgentConfig()
        self._settings = get_settings().rag
    
    @property
    def vector_db(self) -> FaissVectorDB:
        """Lazy loading do vector db."""
        if self._vector_db is None:
            self._vector_db = get_vector_db()
        return self._vector_db
    
    @property
    def llm(self) -> JuremaLLM:
        """Lazy loading do LLM."""
        if self._llm is None:
            self._llm = get_llm()
        return self._llm
    
    def _detect_intent(self, query: str) -> IntentType:
        """
        Detecta a intenção do usuário baseado na query.
        
        Args:
            query: Pergunta/solicitação do usuário
        
        Returns:
            Tipo de intenção detectada
        """
        query_lower = query.lower()
        
        # Verificar palavras-chave em ordem de especificidade
        for keyword in self.DEFENSE_KEYWORDS:
            if keyword in query_lower:
                return IntentType.DEFESA
        
        for keyword in self.PRECEDENT_KEYWORDS:
            if keyword in query_lower:
                return IntentType.PRECEDENTE
        
        for keyword in self.ANALYSIS_KEYWORDS:
            if keyword in query_lower:
                return IntentType.ANALISE
        
        for keyword in self.SUMMARY_KEYWORDS:
            if keyword in query_lower:
                return IntentType.RESUMO
        
        # Default: consulta geral
        return IntentType.CONSULTA
    
    def _detect_action_type(self, query: str, documents: list[Document]) -> TipoAcao:
        """
        Detecta o tipo de ação judicial baseado na query e documentos.
        
        Args:
            query: Pergunta do usuário
            documents: Documentos recuperados
        
        Returns:
            Tipo de ação detectado
        """
        combined_text = query.lower()
        for doc in documents[:3]:  # Analisar top 3 documentos
            combined_text += " " + doc.content.lower()[:500]
        
        # Heurísticas simples
        if any(kw in combined_text for kw in ["consumidor", "cdc", "procon", "tarifa", "cobrança indevida"]):
            return TipoAcao.CONSUMIDOR
        
        if any(kw in combined_text for kw in ["trabalhista", "clt", "rescisão", "verbas", "fgts"]):
            return TipoAcao.TRABALHISTA
        
        if any(kw in combined_text for kw in ["aneel", "regulatório", "concessão", "resolução normativa"]):
            return TipoAcao.REGULATORIO
        
        if any(kw in combined_text for kw in ["execução", "cobrança", "título executivo", "débito"]):
            return TipoAcao.COBRANCA
        
        return TipoAcao.GERAL
    
    def _search_documents(self, query: str) -> list[Document]:
        """
        Busca documentos relevantes.
        
        Args:
            query: Texto da consulta
        
        Returns:
            Lista de documentos ordenados por relevância
        """
        try:
            documents = self.vector_db.search(
                query_text=query,
                limit=self._config.top_k,
                min_score=self._config.min_score
            )
            logger.info(f"Encontrados {len(documents)} documentos relevantes")
            return documents
        except Exception as e:
            logger.error(f"Erro na busca: {e}")
            return []
    
    def _build_context(self, documents: list[Document]) -> str:
        """
        Constrói contexto formatado dos documentos.
        
        Args:
            documents: Lista de documentos
        
        Returns:
            String de contexto formatada
        """
        doc_dicts = [doc.to_dict() for doc in documents]
        return format_documents_for_context(
            doc_dicts,
            max_length=self._config.max_context_length
        )
    
    def _generate_response(
        self,
        query: str,
        context: str,
        intent: IntentType,
        tipo_acao: TipoAcao
    ) -> str:
        """
        Gera resposta usando o LLM.
        
        Args:
            query: Pergunta do usuário
            context: Contexto dos documentos
            intent: Intenção detectada
            tipo_acao: Tipo de ação judicial
        
        Returns:
            Texto da resposta
        """
        # Construir prompt baseado na intenção
        if intent == IntentType.DEFESA:
            messages = build_defense_prompt(query, context, tipo_acao)
        else:
            messages = build_rag_prompt(query, context)
        
        # Gerar resposta
        try:
            response = self.llm.generate(messages)
            return response
        except Exception as e:
            raise LLMGenerationError(cause=e)
    
    def run(self, query: str) -> AgentResponse:
        """
        Executa o pipeline completo do agente.
        
        Args:
            query: Pergunta/solicitação do usuário
        
        Returns:
            AgentResponse com a resposta e metadados
        
        Raises:
            NoRelevantDocumentsError: Se nenhum documento relevante for encontrado
            RAGError: Em caso de erro no pipeline
        """
        with log_operation(logger, "agent_run", query_preview=query[:100]):
            try:
                # 1. Detectar intenção
                intent = self._detect_intent(query)
                logger.info(f"Intenção detectada: {intent.value}")
                
                # 2. Buscar documentos
                documents = self._search_documents(query)
                
                # 3. Verificar se encontrou documentos
                if not documents and self._config.require_documents:
                    raise NoRelevantDocumentsError(query)
                
                # 4. Detectar tipo de ação (se for defesa)
                tipo_acao = TipoAcao.GERAL
                if intent == IntentType.DEFESA:
                    tipo_acao = self._detect_action_type(query, documents)
                    logger.info(f"Tipo de ação: {tipo_acao.value}")
                
                # 5. Construir contexto
                context = self._build_context(documents)
                
                # 6. Gerar resposta
                response_text = self._generate_response(
                    query=query,
                    context=context,
                    intent=intent,
                    tipo_acao=tipo_acao
                )
                
                # 7. Construir resposta
                return AgentResponse(
                    text=response_text,
                    documents_used=[doc.to_dict() for doc in documents],
                    intent=intent,
                    confidence=documents[0].score if documents else 0.0,
                    metadata={
                        "tipo_acao": tipo_acao.value,
                        "num_documents": len(documents),
                        "context_length": len(context)
                    }
                )
                
            except NoRelevantDocumentsError:
                # Retornar mensagem amigável
                return AgentResponse(
                    text=(
                        "Não encontrei documentos relevantes na base de dados da Light "
                        "para responder sua solicitação. Tente reformular sua pergunta "
                        "ou verifique se o índice foi populado corretamente."
                    ),
                    intent=intent if 'intent' in locals() else IntentType.DESCONHECIDO
                )
            
            except JuremaError as e:
                logger.error(f"Erro do Jurema: {e}")
                raise
            
            except Exception as e:
                logger.error(f"Erro inesperado: {e}", exc_info=True)
                raise RAGError(f"Erro no pipeline RAG: {e}", cause=e)


# Instância global
_agent: Optional[JuremaAgent] = None


def get_agent() -> JuremaAgent:
    """Retorna instância singleton do agente."""
    global _agent
    if _agent is None:
        _agent = JuremaAgent()
    return _agent


# Função de compatibilidade
def run_agent(user_query: str) -> tuple[str, list[dict]]:
    """
    Função de compatibilidade com código antigo.
    
    Args:
        user_query: Pergunta do usuário
    
    Returns:
        Tupla (texto_resposta, documentos_usados)
    """
    agent = get_agent()
    response = agent.run(user_query)
    return response.text, response.documents_used
