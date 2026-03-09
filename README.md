# RAG Code Generation API

RAG Code Generation API is an advanced AI-powered programming assistant built using a Retrieval-Augmented Generation architecture combined with an agentic workflow powered by LangGraph.

The system helps developers write, analyze, debug, refactor, and test Python code through an intelligent API interface.

Unlike traditional code assistants, this system integrates hybrid retrieval, graph-based orchestration, secure code execution, and a self-learning pipeline to deliver highly accurate and context-aware responses.

The assistant is exposed as a production-ready REST API built with FastAPI and documented automatically using OpenAPI.

---
## Tech Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,git,github,vscode" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-Orchestration-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/OpenRouter-000000?style=for-the-badge&logo=openai&logoColor=white" />
  <img src="https://img.shields.io/badge/DeepSeek-Coder-1E1E1E?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Mistral-7B-FF6F00?style=for-the-badge&logo=firefox&logoColor=white" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ChromaDB-5A2CA0?style=for-the-badge&logo=databricks&logoColor=white" />
  <img src="https://img.shields.io/badge/Sentence--Transformers-FF4B4B?style=for-the-badge&logo=huggingface&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/BM25-Retrieval-2C3E50?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Cross--Encoder-Reranker-34495E?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RestrictedPython-Sandbox-8E44AD?style=for-the-badge&logo=python&logoColor=white" />
</p>

---
# Overview

This system combines Large Language Models with hybrid retrieval and graph-based orchestration to provide accurate and grounded code assistance.

Instead of using a simple linear pipeline, the assistant operates through a LangGraph workflow that manages state across multiple nodes and dynamically decides which operations should be executed.

The system workflow typically follows these stages:

User Query  
Intent Classification  
Conditional Retrieval  
Hybrid Ranking  
Context Construction  
Code Generation  
Confidence Evaluation  
Self Learning (if necessary)

Using this architecture allows the assistant to perform complex reasoning, maintain execution state, and dynamically adapt to different types of programming requests.

---

# Key Features

## Agentic Workflow with LangGraph

The assistant uses LangGraph to orchestrate the entire pipeline as a directed graph.

Each node in the graph represents a task such as:

- Intent classification  
- Retrieval  
- Code generation  
- Self learning  

State is passed between nodes, allowing the system to track context, intermediate results, and decision logic across the workflow.

This enables complex reasoning paths instead of rigid sequential pipelines.

---

## Intelligent Intent Routing

User queries are automatically classified into one of five intents:

- Explain  
- Generate  
- Debug  
- Refactor  
- Test  

The detected intent determines the branch of the LangGraph workflow that will execute next.

Each intent uses a specialized prompt template and processing path to ensure structured and relevant responses.

---

## Hybrid Retrieval System

The assistant retrieves contextual code examples using a multi-stage retrieval strategy.

### Semantic Retrieval
Dense embeddings are generated using sentence-transformers and stored in ChromaDB.

### Lexical Retrieval
Keyword-based search is performed using BM25.

### Reciprocal Rank Fusion
Results from semantic and lexical retrieval are merged using RRF ranking.

### Cross Encoder Re-ranking
A cross-encoder model evaluates query-document pairs and reorders results for maximum relevance.

This layered retrieval approach significantly improves the quality of context passed to the language model.

---

## Conditional Retrieval

Retrieval is executed conditionally within the LangGraph workflow.

If the intent or query complexity does not require external context, the system can skip the retrieval step and proceed directly to generation.

This optimization reduces latency and improves response speed.

---

## Self Learning Loop

When the system’s confidence score falls below a predefined threshold, the assistant triggers a self-learning workflow.

The assistant requests additional examples from the user.

The provided code is then:

- Validated  
- Safely executed  
- Stored in the knowledge base  

Once validated, the new example becomes part of the retrieval dataset and improves future responses.

---

## Secure Code Execution

All user-provided code is executed inside a secure sandbox.

Security protections include:

- RestrictedPython sandbox execution  
- Blocked unsafe imports  
- Execution timeouts  
- Protection against infinite loops  

This ensures that dynamic learning does not compromise system security.

---

## Stateful Workflow

LangGraph enables stateful execution across the entire pipeline.

The assistant maintains intermediate data between nodes such as:

- User query  
- Intent classification result  
- Retrieved documents  
- Confidence score  

This stateful design improves traceability, debugging capability, and system reliability.

---

# API Interface

The assistant is exposed through a REST API built with FastAPI.

Interactive documentation is automatically generated using OpenAPI and Swagger UI.

Access the documentation at:

```
http://localhost:8000/docs
```

You can interact with the API endpoints directly through the Swagger interface.

---
## API Interface

The assistant exposes an interactive API documentation using Swagger UI.

Access it at:

```
http://localhost:8000/docs
```

<p align="center">
  <img src="API_docs.PNG" width="900">
</p>

# API Endpoints

## Process Query

**POST /api/v1/query**

This endpoint processes a user query and returns a generated response based on the RAG pipeline.

The system performs:

- Intent classification  
- Conditional retrieval  
- Context building  
- Code generation  

Example request:

```json
{
  "query": "Write a Python function that calculates factorial recursively"
}
```

Example response:

```json
{
  "intent": "generate",
  "response": "def factorial(n):\n    if n == 0:\n        return 1\n    return n * factorial(n-1)"
}
```

---

## Learn New Code

**POST /api/v1/learn**

Allows the assistant to learn new code examples and store them in the knowledge base.

The system will:

- Validate the code  
- Execute it in the sandbox  
- Store it in the vector database  

Example request:

```json
{
  "query": "Example of merging two sorted arrays",
  "code": "def merge(arr1, arr2): ..."
}
```

Example response:

```json
{
  "status": "stored",
  "message": "New knowledge successfully added"
}
```

---

## Health Check

**GET /health**

Used to verify that the API server is running correctly.

Example response:

```json
{
  "status": "ok"
}
```

---

# Prerequisites

- Python 3.9 or newer
- OpenRouter API key

---

# Installation and Setup

## 1 Clone the Repository

```bash
git clone <your_repository_url>
cd <project_folder_name>
```

---

## 2 Create Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

Linux / macOS

```bash
source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

---

## 3 Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4 Configure Environment Variables

Copy the environment template.

```bash
cp env.example .env
```

Add your OpenRouter API key.

```
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

---

## 5 Dataset Ingestion

Initialize the vector database and retrieval indexes.

```bash
python dataset_ingestion.py
```

This step must be executed once before running the API.

---

## 6 Run the API Server

```bash
python run.py
```

The server will start at:

```
http://localhost:8000
```

Swagger documentation:

```
http://localhost:8000/docs
```

---

# Project Structure

```
rag_code_gen/
├── run.py
├──docerfile
├──.env
├── dataset_ingestion.py
├── requirements.txt
├── config/
│   └── settings.py
├── utils/
│   └── decorators.py
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints.py
│   ├── graph/
│   │   ├── __init__.py
│   │   └── pipeline.py
│   └── rag/
│       ├── __init__.py
│       ├── router.py
│       ├── llm_client.py
│       ├── vector_store.py
│       ├── sandbox.py
│       ├── self_learning.py
│       ├── system_prompt.py
│       └── retrieval/
│           ├── __init__.py
│           ├── bm25_retriever.py
│           ├── hybrid_retriever.py
│           ├── rrf_fusion.py
│           └── reranker.py
```

---

# Design Philosophy

The system was designed with the following engineering principles.

- Precision over generic generation  
- Hybrid retrieval for contextual grounding  
- Agentic workflow orchestration with LangGraph  
- Secure sandbox execution  
- Stateful pipeline architecture  
- Continuous improvement through self-learning