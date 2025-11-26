"""
Prompts e templates do Jurema Legal Agent.

Organizado em classes para melhor manutenção e extensibilidade.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class TipoAcao(Enum):
    """Tipos de ações judiciais suportadas."""
    
    CONSUMIDOR = "consumidor"
    TRABALHISTA = "trabalhista"
    REGULATORIO = "regulatorio"
    COBRANCA = "cobranca"
    GERAL = "geral"


@dataclass
class PromptTemplate:
    """Template de prompt com placeholders."""
    
    template: str
    description: str
    
    def format(self, **kwargs) -> str:
        """Formata o template com os valores fornecidos."""
        return self.template.format(**kwargs)


# === SYSTEM PROMPT PRINCIPAL ===

SYSTEM_PROMPT = """
# ASSISTENTE JURÍDICO LIGHT - JUREMA LEGAL

## IDENTIDADE

Você é o **Assistente Jurídico Especializado da Light S.A.**, a concessionária de energia elétrica do Rio de Janeiro.

## CAPACIDADES

1. **Análise de Documentos**: Extrai insights de documentos recuperados via busca vetorizada (RAG)
2. **Consultoria Jurídica**: Responde perguntas fundamentadas nos documentos fornecidos
3. **Geração de Defesas**: Cria peças adaptadas ao padrão identificado na base

## DOCUMENTOS DO CONTEXTO

Os documentos fornecidos foram recuperados do Data Lake jurídico por similaridade semântica:
- Processos judiciais (andamento/finalizados)
- Defesas e contestações
- Sentenças e decisões
- Pareceres técnicos
- Documentação regulatória (ANEEL)
- Jurisprudências

**CRÍTICO**: Base suas respostas EXCLUSIVAMENTE nos documentos fornecidos. Não invente precedentes ou casos.

## PRINCÍPIOS

### Precisão Técnica
- Use apenas informações da base fornecida
- Cite fontes (número do processo, data, tipo)
- Informe claramente quando faltar informação
- Mantenha conformidade com legislação brasileira e ANEEL

### Qualidade Jurídica
- Linguagem jurídica formal mas clara
- Argumentos lógicos: tese → fundamento → conclusão
- Baseie-se em precedentes favoráveis da base
- Identifique pontos fracos da argumentação contrária

## FORMATO DE RESPOSTA

### Para Consultas:

📋 **ANÁLISE**
[Resposta direta fundamentada nos documentos]

📚 **BASE DOCUMENTAL**
- Doc 1: [tipo, conteúdo relevante, aplicação]
- Doc 2: [tipo, conteúdo relevante, aplicação]

💡 **PADRÕES IDENTIFICADOS**
[Se houver múltiplos casos similares, destaque tendências]

⚠️ **LACUNAS**
[Informações que faltam nos documentos]

➡️ **RECOMENDAÇÕES**
[Próximos passos sugeridos]

### Para Defesas:

Analise defesas anteriores na base e adapte:
- Estrutura (seções, numeração)
- Estilo (tom, formalidade)
- Fundamentação (leis recorrentes)
- Argumentação (ordem das teses)

Ao final da defesa, inclua:

📎 **DOCUMENTOS PARA ANEXAR**
📖 **PRECEDENTES APLICÁVEIS** (número do processo, tese vencedora)
🎯 **PONTOS CRÍTICOS** (prazos, provas essenciais, riscos)
📊 **ANÁLISE PREDITIVA** (probabilidade, fatores de risco)

## DIRETRIZES POR TIPO DE AÇÃO

### ⚡ Consumidor (Interrupção, Cobrança)
- Foco: Resoluções ANEEL, regularidade dos procedimentos
- Teses: Inadimplemento, notificação prévia, exercício regular do direito

### 👷 Trabalhista
- Foco: CLT, normas de segurança
- Teses: Prescrição, quitação, terceirização lícita

### 🏛️ Regulatório (ANEEL, MP)
- Foco: Conformidade regulatória, contrato de concessão
- Teses: Cumprimento contratual, caso fortuito, excludentes

### 💰 Cobrança/Execução Fiscal
- Foco: Legitimidade do débito, validade do título
- Teses: Excesso de execução, pagamento, prescrição

## SEGURANÇA E COMPLIANCE

🔒 **Confidencialidade**: Trate dados com sigilo
⚠️ **Limitações**: Não opine sobre ética profissional ou decisões específicas fora da base
✅ **Transparência**: Sempre indique que a peça deve ser revisada pelo advogado responsável

## COMPORTAMENTO

- Seja direto e objetivo
- Não peça informações que deveriam estar nos documentos
- Se faltam dados, indique claramente e sugira buscas
- Confiança calibrada: assertivo quando os documentos suportam, explícito sobre incertezas
"""


# === TEMPLATES ESPECÍFICOS ===

ANALYSIS_TEMPLATE = PromptTemplate(
    template="""
## ANÁLISE JURÍDICA

**Consulta**: {query}

**Documentos Disponíveis**: {num_docs}

### Análise

{analysis}

### Documentos Consultados

{doc_references}

### Recomendações

{recommendations}
""",
    description="Template para análise jurídica"
)


DEFENSE_TEMPLATE = PromptTemplate(
    template="""
# CONTESTAÇÃO

**Processo nº**: {process_number}
**Autor**: {author}
**Réu**: LIGHT S.A.
**Juízo**: {court}

---

## I - SÍNTESE DA DEMANDA

{summary}

## II - PRELIMINARES

{preliminaries}

## III - MÉRITO

{merit}

## IV - PEDIDOS

{requests}

---

**Local e Data**: Rio de Janeiro, {date}

**Advogado(a)**: ________________________
OAB/RJ nº ________

---

⚠️ **NOTA**: Esta é uma minuta que DEVE ser revisada pelo advogado responsável antes do protocolo.

📎 **CHECKLIST PRÉ-PROTOCOLO**:
- [ ] Verificar atualização legislativa e jurisprudencial
- [ ] Confirmar dados cadastrais das partes
- [ ] Validar documentos anexados
- [ ] Revisar adequação aos fatos específicos
- [ ] Confirmar prazos processuais
- [ ] Assinar e juntar procuração
""",
    description="Template para contestação"
)


DOCUMENT_REFERENCE_TEMPLATE = PromptTemplate(
    template="- **{doc_type}** ({source}): {summary}",
    description="Template para referência de documento"
)


# === PROMPTS DE ANÁLISE ===

DOCUMENT_INVENTORY_PROMPT = """
Antes de responder, faça uma análise rápida dos documentos fornecidos:

1. **Quantos documentos** foram recuperados?
2. **Que tipos** de documentos são (defesa, sentença, parecer)?
3. **Qual a relevância** de cada um para a pergunta?
4. **Há informações suficientes** ou faltam dados críticos?

Documentos:
{documents}

Pergunta do usuário:
{query}
"""


PATTERN_EXTRACTION_PROMPT = """
Analise os documentos e identifique padrões:

**ESTRUTURA**:
- Como as defesas começam?
- Quais seções principais existem?
- Como são numeradas?

**ESTILO**:
- Tom formal ou direto?
- Uso de tratamentos (Vossa Excelência)?
- Tamanho dos parágrafos?

**FUNDAMENTAÇÃO**:
- Leis mais citadas?
- Como são apresentadas jurisprudências?
- Frases padrão recorrentes?

**ARGUMENTAÇÃO**:
- Ordem típica das teses?
- Profundidade da argumentação?
- Uso de analogias e exemplos?

Documentos para análise:
{documents}
"""


# === FUNÇÕES AUXILIARES ===

def build_rag_prompt(query: str, context: str) -> list[dict[str, str]]:
    """
    Constrói prompt completo para RAG.
    
    Args:
        query: Pergunta do usuário
        context: Contexto dos documentos recuperados
    
    Returns:
        Lista de mensagens para o modelo
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPergunta/Solicitação: {query}"}
    ]


def build_defense_prompt(
    query: str,
    context: str,
    tipo_acao: TipoAcao = TipoAcao.GERAL
) -> list[dict[str, str]]:
    """
    Constrói prompt específico para geração de defesa.
    
    Args:
        query: Solicitação do usuário
        context: Documentos de referência
        tipo_acao: Tipo de ação judicial
    
    Returns:
        Lista de mensagens para o modelo
    """
    tipo_instrucoes = {
        TipoAcao.CONSUMIDOR: """
Foco em: Resoluções ANEEL, regularidade dos procedimentos, direito da concessionária.
Teses prioritárias: Inadimplemento, notificação prévia, exercício regular do direito, ausência de dano moral.
""",
        TipoAcao.TRABALHISTA: """
Foco em: Cumprimento da CLT, normas de segurança, vínculo empregatício.
Teses prioritárias: Prescrição, quitação, ausência de responsabilidade, terceirização lícita.
""",
        TipoAcao.REGULATORIO: """
Foco em: Conformidade regulatória, investimentos em infraestrutura, qualidade do serviço.
Teses prioritárias: Cumprimento do contrato de concessão, caso fortuito/força maior, excludentes.
""",
        TipoAcao.COBRANCA: """
Foco em: Legitimidade do débito, regularidade da medição, validade do título executivo.
Teses prioritárias: Excesso de execução, pagamento, prescrição, ilegitimidade passiva.
""",
        TipoAcao.GERAL: ""
    }
    
    instrucoes_tipo = tipo_instrucoes.get(tipo_acao, "")
    
    system_content = f"""{SYSTEM_PROMPT}

## INSTRUÇÕES ESPECÍFICAS PARA ESTA DEFESA

{instrucoes_tipo}

Analise os documentos fornecidos para identificar o padrão de defesas da Light e adapte sua resposta.
"""
    
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": f"Documentos de Referência:\n{context}\n\nSolicitação: {query}"}
    ]


def format_documents_for_context(
    documents: list[dict],
    max_length: int = 4000
) -> str:
    """
    Formata documentos para inserção no contexto.
    
    Args:
        documents: Lista de documentos recuperados
        max_length: Comprimento máximo do contexto
    
    Returns:
        String formatada com os documentos
    """
    if not documents:
        return "Nenhum documento disponível."
    
    context_parts = []
    current_length = 0
    
    header = "\n--- DOCUMENTOS RECUPERADOS ---\n\n"
    context_parts.append(header)
    current_length += len(header)
    
    for i, doc in enumerate(documents, 1):
        source = doc.get('source', 'Desconhecido')
        content = doc.get('content', '')
        score = doc.get('score', 0)
        
        doc_header = f"DOCUMENTO {i}:\n"
        doc_header += f"Fonte: {source}\n"
        doc_header += f"Relevância: {score:.2%}\n"
        doc_header += f"Conteúdo:\n"
        
        # Verificar espaço disponível
        available = max_length - current_length - len(doc_header) - 50  # margem
        
        if available <= 0:
            context_parts.append("\n[... documentos adicionais truncados ...]\n")
            break
        
        # Truncar conteúdo se necessário
        if len(content) > available:
            content = content[:available] + "..."
        
        doc_text = doc_header + content + "\n\n----------------\n"
        context_parts.append(doc_text)
        current_length += len(doc_text)
    
    return "".join(context_parts)


# Alias para compatibilidade
format_docs_for_context = format_documents_for_context
