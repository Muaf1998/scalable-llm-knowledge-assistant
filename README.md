# Scalable LLM Knowledge Assistant

A containerized Retrieval-Augmented Generation (RAG) AI assistant built with FastAPI, LangChain, Pinecone, Hugging Face, and OpenAI. It answers user queries from document collections, leveraging vector search and embeddings.

## Features
- **FastAPI Backend**: Serves an efficient `/query` endpoint for conversational RAG queries.
- **Worker Pipeline**: Background worker that automatically parses `.pdf` and `.txt` documents from a directory, chunks them, and upserts text embeddings to a Pinecone vector database.
- **Hugging Face Embeddings**: Uses `all-MiniLM-L6-v2` for generating fast and accurate document embeddings.
- **OpenAI Integration**: Uses `gpt-4o-mini` (or your preferred model) via LangChain to generate contextual answers based on retrieved documents.
- **Microservices Architecture**: The API and Worker are isolated and containerized.
- **Production-Ready Kubernetes**: Includes Deployments, Services, ConfigMaps, Secrets, and an HPA for the API scaling based on CPU metrics.

## Quick Start (Local with Docker Compose)

1. Clone the repository:
   ```bash
   git clone https://github.com/Muaf1998/scalable-llm-knowledge-assistant.git
   cd scalable-llm-knowledge-assistant
   ```

2. Create a `.env` file in the root directory and add your API keys:
   ```bash
   touch .env
   ```
   **`.env` format:**
   ```env
   PINECONE_API_KEY=your_pinecone_api_key
   PINECONE_INDEX_NAME=knowledge-index
   OPENAI_API_KEY=your_openai_api_key
   ```

3. Start the services:
   ```bash
   docker compose up --build
   ```

4. Place any PDF or TXT files inside the `docs/` directory. The worker will automatically process and ingest them into Pinecone!

5. Query the API at `http://localhost:8000/query`:
   ```bash
   curl -X POST "http://localhost:8000/query" \
        -H "Content-Type: application/json" \
        -d '{"query": "What are the main points in my document?"}'
   ```

## Kubernetes Deployment
To deploy this architecture to a Kubernetes cluster:

1. Update the base64-encoded secrets inside `k8s/secrets.yaml` (or manage them securely with external secret operators).
2. Apply the manifests:
   ```bash
   kubectl apply -f k8s/
   ```
3. Monitor your pods and the autoscaler:
   ```bash
   kubectl get pods
   kubectl get hpa
   ```

## Architecture Diagram (Conceptual)
```
[ User ] --> [ FastAPI Service ] --> (LangChain + OpenAI LLM)
                    ^
                    | (Retrieval)
                    v
              [ Pinecone Vector DB ]
                    ^
                    | (Upsert)
[ Docs ] --> [ Worker Service ] --> (Hugging Face Embeddings)
```
