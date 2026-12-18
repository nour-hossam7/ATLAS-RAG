# ELORA — Evidence-Grounded Bilingual AI Knowledge Platform

<p align="center">
  <strong>Ask your knowledge. Get answers backed by evidence.</strong><br/>
  A local-first, bilingual (Arabic/English) RAG platform for searching across documents, spreadsheets, and structured databases.
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1XLfrpTZS0PJXK3BPF7uTv8CEr8sFAQCH/view?usp=sharing">▶ Watch the project demo</a>
  ·
  <a href="https://github.com/nour-hossam7/ATLAS-RAG">GitHub Repository</a>
</p>

---

## Overview

ELORA is a bilingual AI knowledge workspace designed to make information distributed across different sources easier to search, understand, and verify.

Instead of returning an answer without context, ELORA follows a retrieval-augmented workflow: it searches connected knowledge sources, assembles relevant evidence, generates an answer, and validates whether the answer is actually supported. When the available evidence is insufficient, the system can communicate that limitation rather than presenting an unsupported claim as fact.

The platform supports questions in **Arabic and English** and is designed around a **local-first** architecture using locally hosted language-model inference.

## Demo

**[Watch the full video demonstration on Google Drive](https://drive.google.com/file/d/1XLfrpTZS0PJXK3BPF7uTv8CEr8sFAQCH/view?usp=sharing)**

The demo walks through the ELORA interface and representative question-answering workflows.

## Screenshots

### ELORA workspace

![ELORA workspace](docs/images/01-elora-workspace.webp)

### Arabic question with a grounded answer

![Arabic grounded answer](docs/images/02-arabic-grounded-answer.webp)

### English question and structured-data answer

![English SQL answer](docs/images/03-english-sql-answer.webp)

### Execution timeline and retrieval stages

![Execution timeline](docs/images/04-execution-timeline.webp)

### Source management and ingestion

![Sources management](docs/images/05-sources-management.webp)

## Key Features

- **Bilingual question answering:** Ask questions in Arabic or English, with RTL/LTR interface support.
- **Multi-source knowledge ingestion:** Work with PDF documents, Excel workbooks, and PostgreSQL sources.
- **Hybrid retrieval:** Combine semantic (dense-vector) retrieval with keyword-based retrieval to improve evidence discovery.
- **Evidence-grounded generation:** Generate answers using retrieved context and distinguish retrieved items from citations that support the final answer.
- **Evidence validation:** Identify supported, partially supported, and insufficient-evidence responses instead of treating every retrieved result as proof.
- **Structured data querying:** Support structured questions through a Text-to-SQL workflow with read-only database access.
- **Knowledge graph exploration:** Inspect entities and their relationships.
- **Execution visibility:** Follow the stages of a query through the execution timeline.
- **Source traceability:** Inspect evidence metadata and source locations.
- **Local-first inference:** Use Ollama-hosted local language models rather than requiring a hosted LLM API for generation.

## How It Works

1. **Ask:** The user submits a question in Arabic or English.
2. **Plan:** The backend determines the appropriate retrieval path for the question.
3. **Retrieve:** ELORA searches relevant sources using hybrid retrieval and structured-data paths where applicable.
4. **Assemble context:** Relevant evidence is collected and prepared for generation.
5. **Generate:** The local language model drafts an answer grounded in the retrieved context.
6. **Validate:** The system checks whether the answer is supported by the available evidence and exposes supporting citations when available.

> Retrieval does not automatically mean that a result supports the answer. ELORA treats retrieved context and validated supporting citations as separate concepts.

## Supported Source Types

| Source | Role |
|---|---|
| PDF | Extract searchable document text and retain source-location metadata. |
| Excel | Ingest workbook content while preserving sheet and row context. |
| PostgreSQL | Inspect and query structured data through a read-only connection. |

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | Next.js, React, TypeScript |
| Backend | Python, FastAPI |
| Data & vector storage | PostgreSQL, pgvector |
| Embeddings | Multilingual E5 |
| Local LLM runtime | Ollama |
| Language model | Qwen3 4B |
| Retrieval | Dense retrieval, BM25, Reciprocal Rank Fusion (RRF) |
| Additional capabilities | Text-to-SQL, Knowledge Graph, evidence validation |

## Engineering Challenges

Some of the most important engineering work involved making retrieval dependable across different languages and source formats:

- **Arabic text handling:** PDF extraction and Arabic text normalization required attention to character order, diacritics, and spelling variations to improve retrieval quality.
- **Arabic/English retrieval consistency:** Different writing conventions and mixed-language content made it important to combine semantic and lexical retrieval.
- **Evidence quality:** A retrieved chunk is not necessarily proof. The validation workflow distinguishes contextual results from evidence that actually supports an answer.
- **Structured and unstructured data:** PDF, Excel, and PostgreSQL require different ingestion and retrieval strategies while preserving traceability.
- **Transparent execution:** The execution timeline and evidence panel make the retrieval and validation process easier to inspect.

## Example Evaluation Scenarios

The project was exercised with representative questions such as:

- Asking in Arabic about a store policy and checking the supporting document citation.
- Asking in English about an order and retrieving the related customer and order information from structured data.
- Asking questions that require relationships between products, suppliers, or customers.
- Asking for information that is not present in the available evidence and checking that the system does not invent an answer.

The screenshots above show examples from the running application. Results depend on the currently connected sources and indexed workspace data.

## Running Locally

The repository contains the application source code and setup files. To run the project locally, follow the setup instructions and environment requirements documented in the repository.

At a high level, the application requires:

- Python environment for the FastAPI backend.
- Node.js environment for the Next.js frontend.
- PostgreSQL with the required vector extension.
- Ollama with the configured local model.
- Environment configuration for the database and local services.

**Important:** Configure your own local environment variables. Do not commit `.env` files, passwords, API keys, database credentials, or private source data.

## Current Scope and Limitations

- Scanned/image-only PDFs require OCR before their contents can be searched reliably.
- Retrieval quality depends on source quality, extraction quality, chunking, and the indexed content.
- Local model speed and capacity depend on the available hardware.
- The system should be evaluated on a larger and more diverse dataset before making production-level accuracy claims.

## Future Improvements

- Add OCR support for scanned PDFs.
- Expand bilingual evaluation datasets and regression tests.
- Improve reranking and retrieval evaluation on larger datasets.
- Extend access control, workspace governance, and multi-tenant capabilities.
- Improve observability and performance for larger knowledge collections.

## Project Goals

ELORA explores how a practical RAG system can move beyond simple chatbot responses toward **traceable, inspectable, and evidence-grounded answers** across multiple data sources and two languages.

---

## Author

**Nour Hossam**  
Computer Science Student | AI & RAG Engineering

- GitHub: [nour-hossam7](https://github.com/nour-hossam7)
- Project repository: [ATLAS-RAG](https://github.com/nour-hossam7/ATLAS-RAG)
- Demo video: [Watch ELORA](https://drive.google.com/file/d/1XLfrpTZS0PJXK3BPF7uTv8CEr8sFAQCH/view?usp=sharing)

---

<p align="center">
  <sub>Built as an engineering project focused on bilingual retrieval, local AI, and verifiable answers.</sub>
</p>
