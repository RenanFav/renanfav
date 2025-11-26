"""
Interface Streamlit do Jurema Legal Agent.

Features:
- Chat interativo
- Exibição de documentos consultados
- Status do sistema
- Histórico de conversas
- Streaming de respostas (quando suportado)
"""

import streamlit as st
from datetime import datetime
from typing import Optional

# Configuração da página (deve ser a primeira chamada Streamlit)
st.set_page_config(
    page_title="Jurema Legal - Light",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Imports do projeto
from agent_logic import JuremaAgent, AgentResponse, IntentType, get_agent
from config import get_settings
from exceptions import JuremaError
from logger import get_logger
from vector_db import get_vector_db

logger = get_logger(__name__)


# === CSS Customizado ===
st.markdown("""
<style>
    /* Tema Light (empresa) */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Botões verdes (cor da Light) */
    .stButton > button {
        background-color: #009639;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background-color 0.3s;
    }
    
    .stButton > button:hover {
        background-color: #007a2e;
    }
    
    /* Cards de documento */
    .doc-card {
        background-color: white;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #009639;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Badge de relevância */
    .relevance-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    .relevance-high {
        background-color: #d4edda;
        color: #155724;
    }
    
    .relevance-medium {
        background-color: #fff3cd;
        color: #856404;
    }
    
    .relevance-low {
        background-color: #f8d7da;
        color: #721c24;
    }
    
    /* Status indicators */
    .status-ok {
        color: #009639;
    }
    
    .status-warning {
        color: #ffc107;
    }
    
    .status-error {
        color: #dc3545;
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .user-message {
        background-color: #e3f2fd;
    }
    
    .assistant-message {
        background-color: white;
        border: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)


# === Funções Auxiliares ===

def get_relevance_class(score: float) -> str:
    """Retorna classe CSS baseada no score de relevância."""
    if score >= 0.7:
        return "relevance-high"
    elif score >= 0.4:
        return "relevance-medium"
    return "relevance-low"


def get_relevance_label(score: float) -> str:
    """Retorna label de relevância."""
    if score >= 0.7:
        return "Alta"
    elif score >= 0.4:
        return "Média"
    return "Baixa"


def format_document_card(doc: dict, index: int) -> str:
    """Formata card de documento em HTML."""
    score = doc.get('score', 0)
    source = doc.get('source', 'Desconhecido')
    content = doc.get('content', '')[:300]
    
    relevance_class = get_relevance_class(score)
    relevance_label = get_relevance_label(score)
    
    return f"""
    <div class="doc-card">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
            <strong>📄 Documento {index + 1}</strong>
            <span class="relevance-badge {relevance_class}">
                Relevância: {relevance_label} ({score:.1%})
            </span>
        </div>
        <div style="color: #666; font-size: 0.875rem; margin-bottom: 0.5rem;">
            <strong>Fonte:</strong> {source}
        </div>
        <div style="font-size: 0.875rem; color: #333;">
            {content}...
        </div>
    </div>
    """


def check_system_status() -> dict:
    """Verifica status dos componentes do sistema."""
    status = {
        "vector_db": {"ok": False, "message": "Não verificado"},
        "llm": {"ok": False, "message": "Não verificado"},
        "databricks": {"ok": False, "message": "Não verificado"}
    }
    
    settings = get_settings()
    
    # Vector DB
    try:
        db = get_vector_db()
        stats = db.get_stats()
        if stats.total_documents > 0:
            status["vector_db"] = {
                "ok": True,
                "message": f"{stats.total_documents} documentos"
            }
        else:
            status["vector_db"] = {
                "ok": False,
                "message": "Índice vazio"
            }
    except Exception as e:
        status["vector_db"] = {"ok": False, "message": str(e)[:50]}
    
    # Databricks
    if settings.databricks.is_configured:
        status["databricks"] = {"ok": True, "message": "Configurado"}
    else:
        status["databricks"] = {"ok": False, "message": "Não configurado"}
    
    # LLM (verificação lazy)
    status["llm"] = {"ok": True, "message": settings.llm.model_id}
    
    return status


# === Sidebar ===

def render_sidebar():
    """Renderiza a sidebar com status e configurações."""
    with st.sidebar:
        st.image("https://via.placeholder.com/200x60?text=LIGHT", width=200)
        st.title("⚡ Jurema Legal")
        st.markdown("---")
        
        # Status do Sistema
        st.subheader("📊 Status do Sistema")
        
        status = check_system_status()
        
        # Vector DB
        if status["vector_db"]["ok"]:
            st.success(f"✅ Vector DB: {status['vector_db']['message']}")
        else:
            st.warning(f"⚠️ Vector DB: {status['vector_db']['message']}")
        
        # Databricks
        if status["databricks"]["ok"]:
            st.success(f"✅ Databricks: {status['databricks']['message']}")
        else:
            st.info(f"ℹ️ Databricks: {status['databricks']['message']}")
        
        # LLM
        st.info(f"🤖 LLM: {status['llm']['message']}")
        
        st.markdown("---")
        
        # Ações rápidas
        st.subheader("⚙️ Ações")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Limpar Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.button("🔄 Recarregar", use_container_width=True):
                st.cache_data.clear()
                st.rerun()
        
        st.markdown("---")
        
        # Informações
        st.subheader("ℹ️ Sobre")
        st.markdown("""
        **Jurema Legal** é o assistente jurídico 
        inteligente da Light S.A.
        
        Utiliza:
        - 🧠 LLM Jurema-7B
        - 📚 RAG com FAISS
        - 🔗 Integração Databricks
        
        **Versão**: 2.0
        """)


# === Chat Interface ===

def render_chat():
    """Renderiza interface principal de chat."""
    st.title("⚡ Jurema - Assistente Jurídico")
    st.markdown("Faça perguntas sobre processos, solicite análises ou peça geração de defesas.")
    
    # Inicializar histórico
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "processing" not in st.session_state:
        st.session_state.processing = False
    
    # Exibir mensagens anteriores
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Mostrar documentos se existirem
            if message["role"] == "assistant" and "documents" in message:
                docs = message["documents"]
                if docs:
                    with st.expander(f"📚 Documentos Consultados ({len(docs)})", expanded=False):
                        for i, doc in enumerate(docs):
                            st.markdown(format_document_card(doc, i), unsafe_allow_html=True)
    
    # Input do usuário
    if prompt := st.chat_input("Digite sua pergunta ou solicitação..."):
        # Adicionar mensagem do usuário
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Processar resposta
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            docs_placeholder = st.empty()
            
            with st.spinner("🔍 Consultando documentos e gerando resposta..."):
                try:
                    # Executar agente
                    agent = get_agent()
                    response = agent.run(prompt)
                    
                    # Exibir resposta
                    response_placeholder.markdown(response.text)
                    
                    # Exibir documentos
                    if response.documents_used:
                        with docs_placeholder.expander(
                            f"📚 Documentos Consultados ({len(response.documents_used)})",
                            expanded=False
                        ):
                            for i, doc in enumerate(response.documents_used):
                                st.markdown(format_document_card(doc, i), unsafe_allow_html=True)
                    
                    # Salvar no histórico
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response.text,
                        "documents": response.documents_used,
                        "intent": response.intent.value,
                        "timestamp": datetime.now().isoformat()
                    })
                    
                except JuremaError as e:
                    error_msg = f"❌ Erro: {e.message}"
                    response_placeholder.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Erro inesperado: {str(e)}"
                    response_placeholder.error(error_msg)
                    logger.error(f"Erro no chat: {e}", exc_info=True)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })


# === Exemplos de Uso ===

def render_examples():
    """Renderiza seção de exemplos de uso."""
    if len(st.session_state.get("messages", [])) == 0:
        st.markdown("### 💡 Exemplos de Uso")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🔍 Consultas**
            - "Quais são os precedentes em casos de interrupção de energia?"
            - "Busque jurisprudências sobre cobrança de energia retroativa"
            """)
        
        with col2:
            st.markdown("""
            **📝 Defesas**
            - "Gere uma defesa para ação de consumidor sobre cobrança indevida"
            - "Elabore contestação para processo trabalhista de horas extras"
            """)
        
        with col3:
            st.markdown("""
            **📊 Análises**
            - "Analise os riscos do processo nº XXX"
            - "Resuma os principais argumentos usados em casos similares"
            """)


# === Main ===

def main():
    """Função principal da aplicação."""
    render_sidebar()
    render_chat()
    render_examples()


if __name__ == "__main__":
    main()
