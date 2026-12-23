"""Answer questions from your own documents: BM25 retrieval plus a local LLM through Ollama."""
import json
import math
import re
import urllib.request
from collections import Counter
from pathlib import Path


def words(text):
    return re.findall(r"\w+", text.lower())


def chunk(text, size=120, overlap=30):
    tokens = text.split()
    step = size - overlap
    return [" ".join(tokens[i:i + size]) for i in range(0, max(len(tokens) - overlap, 1), step)] if tokens else []


class Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b, self.chunks, self.counts, self.df = k1, b, [], [], Counter()

    def add(self, source, text):
        for c in chunk(text):
            count = Counter(words(c))
            self.chunks.append({"source": source, "text": c})
            self.counts.append(count)
            self.df.update(count.keys())

    def add_folder(self, folder):
        for f in sorted(Path(folder).rglob("*")):
            if f.suffix.lower() in {".txt", ".md"}:
                self.add(f.name, f.read_text(encoding="utf8"))

    def search(self, query, k=4):
        n = len(self.chunks)
        average = sum(sum(c.values()) for c in self.counts) / max(n, 1)
        scored = []
        for chunk_, count in zip(self.chunks, self.counts):
            norm = self.k1 * (1 - self.b + self.b * sum(count.values()) / average)
            score = sum(math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5)) * count[w] * (self.k1 + 1) / (count[w] + norm)
                        for w in set(words(query)) if count[w])
            if score > 0:
                scored.append({**chunk_, "score": score})
        return sorted(scored, key=lambda r: -r["score"])[:k]


def build_prompt(question, passages):
    context = "\n\n".join(f"[{i}] ({p['source']}) {p['text']}" for i, p in enumerate(passages, 1))
    return ("Answer the question using only the passages below and cite them like [1]. "
            "If they do not contain the answer, say you do not know.\n\n"
            f"{context}\n\nQuestion: {question}\nAnswer:")


def ollama(prompt, model="llama3.2", url="http://localhost:11434/api/generate"):
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as r:
        return json.load(r)["response"].strip()


def answer(index, question, generate=ollama, k=4):
    passages = index.search(question, k)
    if not passages:
        return {"answer": "I could not find anything about that in the documents.", "sources": []}
    return {"answer": generate(build_prompt(question, passages)), "sources": sorted({p["source"] for p in passages})}
