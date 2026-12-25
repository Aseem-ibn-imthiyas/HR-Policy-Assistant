# English HR Policy Assistant

An AI-powered, English-only HR Policy Assistant built with **Python, FastAPI, Ollama, Qdrant, and Retrieval-Augmented Generation (RAG)**.

The application allows employees to ask questions about HR policies and receive evidence-based answers grounded in an uploaded HR policy handbook. Answers include references to the original PDF document and page numbers.

If the available policy documents do not contain sufficient information to answer a question, the assistant responds with **Not Found** rather than inventing policy details.

## Key Features

- **English-only question answering** – Accepts questions in English.
- **Retrieval-Augmented Generation (RAG)** – Combines document retrieval with local language model generation.
- **PDF document processing** – Extracts and processes text from HR policy PDF documents.
- **Semantic search** – Uses vector embeddings to identify relevant policy content.
- **Hybrid retrieval** – Combines dense vector retrieval and BM25 keyword retrieval.
- **Context-aware answers** – Generates answers using retrieved policy evidence.
- **Source references** – Returns document names and original PDF page numbers.
- **Evidence-based responses** – Returns Not Found when the available policies do not support an answer.
- **Local AI processing** – Uses Ollama to run the embedding and generation models locally.
- **REST API** – Provides endpoints through FastAPI.
- **API documentation** – Interactive Swagger UI.

## Technology Stack

| Category | Technology |
| --- | --- |
| Programming Language | Python |
| API Framework | FastAPI |
| Data Validation | Pydantic |
| AI Model Runtime | Ollama |
| Embedding Model | BGE-M3 |
| Generation Model | Qwen2.5:3B |
| Vector Database | Qdrant |
| Retrieval | Dense Vector Search + BM25 |
| PDF Processing | PyMuPDF |
| Tokenization | tiktoken |
| HTTP Client | HTTPX |
| API Documentation | Swagger UI / OpenAPI |

## System Architecture

```mermaid
flowchart TD
    A[Employee] --> B[FastAPI REST API]
    B --> C[Question Validation]
    C --> D[Hybrid Retrieval]
    D --> E[Qdrant Vector Search]
    D --> F[BM25 Keyword Search]
    E --> G[Rank Fusion]
    F --> G
    G --> H[Context Preparation]
    H --> I[Qwen2.5:3B via Ollama]
    I --> J[Evidence-Based Answer]
    J --> K[Answer and PDF Source References]
```

### Document Ingestion Pipeline

```mermaid
flowchart TD
    A[HR Policy PDF] --> B[PDF Text Extraction]
    B --> C[English Page Processing]
    C --> D[Section-Aware Text Chunking]
    D --> E[BGE-M3 Embeddings]
    E --> F[Qdrant Vector Database]
```

## Project Structure

```text
HR-Policy-Assistant/
│
├── app/
│   ├── api/
│   │   └── qa.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   └── ollama_client.py
│   │
│   ├── ingestion/
│   │   ├── pdf_processor.py
│   │   └── text_chunker.py
│   │
│   ├── services/
│   │   ├── bm25_service.py
│   │   ├── context_service.py
│   │   ├── embedding_service.py
│   │   ├── generation_service.py
│   │   ├── ingestion_service.py
│   │   ├── qa_service.py
│   │   ├── retrieval_service.py
│   │   └── vector_store.py
│   │
│   └── main.py
│
├── documents/
│   └── sample_policies/
│       └── employee_hr_policy_handbook.pdf
│
├── ingest_handbook.py
├── benchmark_api.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Prerequisites

Install the following before running the application:

- Python 3.13 or later
- Ollama
- Git

The application uses these Ollama models:

- `bge-m3` – Text embedding generation.
- `qwen2.5:3b` – Answer generation.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HR-Policy-Assistant
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual repository URL.

### 2. Create a virtual environment

**Windows CMD:**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file:

```cmd
copy .env.example .env
```

Review `.env` and adjust the configuration if necessary.

### 5. Download the required Ollama models

```cmd
ollama pull bge-m3
ollama pull qwen2.5:3b
```

Make sure the Ollama service is running and accessible at the configured URL.

### 6. Ingest the HR policy handbook

Run:

```cmd
python ingest_handbook.py
```

The ingestion process:

1. Extracts text from the PDF.
2. Processes the English policy pages.
3. Splits the content into policy-aware text chunks.
4. Generates embeddings using BGE-M3.
5. Stores the embeddings and document metadata in Qdrant.

The included handbook is used as the initial example document.

### 7. Start the API server

```cmd
python -m uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

## API Documentation

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### Ask an HR Policy Question

## Endpoint

```http
POST /api/v1/ask
```

## Request body

```json
{
  "question": "What is the company's overtime policy?"
}
```

## Example successful response

```json
{
  "question": "What is the company's overtime policy?",
  "answer": "The answer is generated from the relevant HR policy evidence.",
  "sources": [
    {
      "document_name": "employee_hr_policy_handbook.pdf",
      "page_number": 4,
      "relevance_score": 0.05
    }
  ],
  "status": "success"
}
```

*The answer and relevance score above are illustrative response values.*

## Response status values

| Status | Description |
| --- | --- |
| `success` | Relevant policy evidence was found and an answer was generated. |
| `not_found` | The available policy documents do not support an answer. |

## Configuration

Application configuration is managed through environment variables.

| Variable | Description |
| --- | --- |
| `APP_NAME` | Application name |
| `APP_VERSION` | Application version |
| `APP_ENV` | Application environment |
| `OLLAMA_BASE_URL` | Ollama service URL |
| `EMBEDDING_MODEL` | Embedding model |
| `GENERATION_MODEL` | Generation model |
| `QDRANT_PATH` | Local Qdrant storage directory |
| `QDRANT_COLLECTION` | Qdrant collection name |
| `VECTOR_SIZE` | Embedding vector dimensions |
| `RETRIEVAL_LIMIT` | Retrieval configuration |
| `CONTEXT_LIMIT` | Context preparation configuration |

See `.env.example` for the configuration template.

## Security and Privacy

- Environment secrets are stored in `.env`, which is excluded from Git.
- Local vector database files are excluded from Git.
- Ollama models run locally.
- Questions containing Arabic characters are rejected by the API.
- Only English-language question answering is supported.

## Limitations

- Answers depend on the content and quality of the ingested HR policy documents.
- The application requires Ollama and the configured local models.
- The system does not replace official HR advice or organizational policy interpretation.
- Unsupported policy questions may return Not Found.

## Future Improvements

- Support ingestion of multiple HR policy documents.
- Improve document management and re-ingestion workflows.
- Add authentication and role-based access control.
- Develop a dedicated employee-facing web interface.
- Expand automated integration and regression testing.

## Author

Developed as a personal software engineering project to explore document-based AI assistants, hybrid information retrieval, local language models, and REST API development.

---

**English HR Policy Assistant**
Python | FastAPI | Ollama | Qdrant | RAG
