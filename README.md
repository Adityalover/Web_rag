# Mini Web RAG

This project implements the workflow from `Web_RAG_Workflow.pdf`:

`query -> embedding -> web search -> fetch pages -> content extraction -> chunking -> vector search -> optional rerank -> prompt -> LLM/fallback answer -> citations`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
copy .env.example .env
```

Add `OPENAI_API_KEY` to `.env` if you want generated LLM answers. Without a key, the app still runs and returns an extractive answer from retrieved web snippets.

## Run

```powershell
web-rag "What is retrieval augmented generation?"
```

## Run The Web App

```powershell
python -m web_rag.web_app
```

Then open `http://127.0.0.1:8000`.

After reinstalling the package with `pip install -e .`, you can also run:

```powershell
web-rag-app
```

You can also bypass web search and retrieve from specific pages:

```powershell
web-rag "What is RAG?" --url https://en.wikipedia.org/wiki/Retrieval-augmented_generation
```

Useful flags:

```powershell
web-rag "your question" --results 8 --top-k 6 --no-rerank
web-rag "your question" --show-context
```

## Project Structure

- `src/web_rag/search.py` - web search with DuckDuckGo HTML results.
- `src/web_rag/fetch.py` - page download and readable text extraction.
- `src/web_rag/chunking.py` - overlapping text chunks.
- `src/web_rag/embeddings.py` - lightweight local hashed embeddings.
- `src/web_rag/vector_store.py` - in-memory cosine similarity retrieval.
- `src/web_rag/rerank.py` - optional lexical reranking.
- `src/web_rag/llm.py` - OpenAI answer generation or extractive fallback.
- `src/web_rag/pipeline.py` - orchestrates the full workflow.

## Notes

The default search provider uses public DuckDuckGo HTML results. For production use, replace `DuckDuckGoSearchClient` with a paid search API such as Bing Web Search, SerpAPI, Brave Search, or Tavily for stronger reliability and terms-of-service alignment.

# Web_rag
