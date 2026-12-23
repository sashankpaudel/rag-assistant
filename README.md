# RAG assistant

Answers questions from your own text and Markdown files, with sources. BM25 finds the passages and a local model writes the answer through Ollama.

I first built a version of this project in 2023-24 at Bajra Technologies. That code was lost with an old laptop, so this is a new implementation written in December 2026, not the original code. It was rebuilt with AI assistance.

## Use

```bash
pip install -r requirements.txt
```

```bash
ollama pull llama3.2
uvicorn app:app
curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "How many books can I borrow?"}'
```

Set `DOCS` to use another folder. If nothing relevant is found, the model is not called.

## Tests

```bash
python -m unittest
```
