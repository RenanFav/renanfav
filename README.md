# ⚡ Jurema Legal - Assistente Jurídico Inteligente

Sistema de assistência jurídica especializado para o setor jurídico da **Light S.A.**, utilizando LLM open source com RAG (Retrieval-Augmented Generation).

## 🎯 Objetivo

Fornecer um assistente inteligente que:
- ✅ Responde perguntas jurídicas baseadas em documentos da Light
- ✅ Gera defesas e peças jurídicas adaptadas ao padrão da empresa
- ✅ Consulta precedentes e casos similares
- ✅ Utiliza busca vetorial para recuperação de documentos relevantes

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                    STREAMLIT UI                              │
│                 Interface Web Interativa                     │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                    AGENT LOGIC                               │
│              Orquestração RAG + Detecção de Intenção        │
└──────────┬─────────────────────────────────┬────────────────┘
           │                                 │
           ▼                                 ▼
┌──────────────────┐               ┌──────────────────┐
│   FAISS Vector   │               │   Jurema LLM     │
│   Database       │               │   (7B params)    │
│                  │               │                  │
│  • Embeddings    │               │  • Geração       │
│  • Busca         │               │  • Chat          │
│  • Persistência  │               │  • Streaming     │
└────────┬─────────┘               └──────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│                    DATABRICKS                                │
│              Data Lake Jurídico (fonte de documentos)       │
└─────────────────────────────────────────────────────────────┘
```

## 📦 Componentes

| Componente | Tecnologia | Descrição |
|------------|------------|-----------|
| **LLM** | [Jurema-7B](https://huggingface.co/Jurema-br/Jurema-7B) | Modelo open source brasileiro |
| **Vector DB** | FAISS | Facebook AI Similarity Search |
| **Embeddings** | SentenceTransformers | Multilingual MPNet |
| **Data Source** | Databricks SQL | Data Lake corporativo |
| **Interface** | Streamlit | Web UI interativa |
| **Config** | Pydantic | Validação de configurações |

## 📋 Pré-requisitos

- Python 3.10+
- GPU recomendada (NVIDIA com CUDA)
- 16GB+ RAM (CPU) ou 8GB+ VRAM (GPU)
- Acesso ao Databricks da Light (opcional)

## 🚀 Instalação

### 1. Clone o repositório

```bash
git clone <repo-url>
cd jurema-legal
```

### 2. Crie um ambiente virtual

```bash
python -m venv venv

# Linux/Mac
source venv/bin/activate

# Windows
.\venv\Scripts\Activate.ps1
```

### 3. Instale as dependências

```bash
# Instalação básica
pip install -r requirements.txt

# Com suporte a GPU (CUDA 11.8)
pip install torch --extra-index-url https://download.pytorch.org/whl/cu118
pip install faiss-gpu
```

### 4. Configure as variáveis de ambiente

```bash
cp .env.example .env
# Edite o arquivo .env com suas configurações
```

## 📊 Estrutura do Projeto

```
jurema-legal/
├── app.py                 # Interface Streamlit
├── agent_logic.py         # Lógica do agente RAG
├── jurema_model.py        # Wrapper do LLM
├── vector_db.py           # FAISS Vector Database
├── embeddings.py          # Geração de embeddings
├── databricks_connector.py # Conexão Databricks
├── prompts.py             # Prompts e templates
├── config.py              # Configurações (Pydantic)
├── exceptions.py          # Exceções customizadas
├── logger.py              # Sistema de logging
├── utils.py               # Funções utilitárias
├── ingest_databricks.py   # Script de ingestão
├── requirements.txt       # Dependências
├── .env.example           # Template de configuração
├── .gitignore             # Arquivos ignorados
└── README.md              # Documentação
```

## 🎮 Uso

### Iniciar a aplicação

```bash
streamlit run app.py
```

Acesse: `http://localhost:8501`

### Popular o banco vetorial

```bash
# Do Databricks (requer configuração)
python ingest_databricks.py --limit 100

# Opções
python ingest_databricks.py --help
```

### Exemplos de uso

**Consulta simples:**
```
Quais são os precedentes da Light em casos de interrupção de energia?
```

**Geração de defesa:**
```
Gere uma defesa para ação de consumidor sobre cobrança indevida, 
processo nº 1234567-89.2024.8.19.0001
```

**Análise:**
```
Analise os riscos processuais em casos de falha no fornecimento de energia
```

## ⚙️ Configuração

### Variáveis de Ambiente

| Variável | Descrição | Padrão |
|----------|-----------|--------|
| `FAISS_INDEX_PATH` | Caminho do índice | `./faiss_index` |
| `FAISS_INDEX_TYPE` | Tipo de índice | `IndexFlatL2` |
| `LLM_MODEL_ID` | Modelo no HuggingFace | `Jurema-br/Jurema-7B` |
| `LLM_TEMPERATURE` | Criatividade | `0.2` |
| `RAG_TOP_K` | Documentos recuperados | `5` |
| `RAG_MIN_SCORE` | Score mínimo | `0.1` |

### Otimização para GPU

```env
LLM_DEVICE_MAP=auto
LLM_LOAD_IN_4BIT=true  # Reduz uso de VRAM
```

### Otimização para CPU

```env
LLM_DEVICE_MAP=cpu
LLM_LOAD_IN_8BIT=false  # float32 é mais estável em CPU
```

## 🔧 Troubleshooting

### Erro: "CUDA out of memory"

```bash
# Use quantização 4-bit
export LLM_LOAD_IN_4BIT=true
pip install bitsandbytes
```

### Erro: "Databricks connection failed"

1. Verifique credenciais no `.env`
2. Teste conexão:
```python
from databricks_connector import get_databricks_connector
conn = get_databricks_connector()
print(conn.test_connection())
```

### Erro: "Vector DB empty"

```bash
# Popule o índice
python ingest_databricks.py --limit 50
```

### Erro: "Model loading slow"

```bash
# Use safetensors (mais rápido)
pip install safetensors
```

## 📈 Métricas de Performance

| Operação | Tempo Típico |
|----------|--------------|
| Busca vetorial | ~50ms |
| Geração de embedding | ~100ms |
| Geração LLM (GPU) | 5-15s |
| Geração LLM (CPU) | 30-60s |

## 🔒 Segurança

- ⚠️ **Nunca commite** o arquivo `.env`
- 🔐 Mantenha tokens e credenciais seguros
- 📋 Documentos jurídicos são confidenciais
- 🛡️ Use HTTPS em produção

## 🤝 Contribuindo

1. Documente o problema/sugestão
2. Crie branch: `git checkout -b feature/minha-feature`
3. Teste localmente
4. Submeta PR para revisão

## 📄 Licença

Uso interno - Light S.A.

## 📞 Suporte

- **Time de Tecnologia**: tecnologia@light.com.br
- **Departamento Jurídico**: juridico@light.com.br

---

**Versão**: 2.0  
**Última atualização**: Novembro 2025  
**Mantido por**: Equipe de Ciência de Dados - Light S.A.
