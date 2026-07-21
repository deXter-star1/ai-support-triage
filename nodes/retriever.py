"""
Node 2: The Retriever. Semantic search over docs/ using ChromaDB.
"""

import os
import glob

import chromadb

DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
COLLECTION_NAME = "support_docs"
TOP_K = 3


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    if collection.count() == 0:
        _load_docs_into(collection)
    return collection


def _load_docs_into(collection):
    doc_paths = glob.glob(os.path.join(DOCS_DIR, "*.md"))
    documents = []
    ids = []
    for path in doc_paths:
        with open(path, "r") as f:
            documents.append(f.read())
        ids.append(os.path.splitext(os.path.basename(path))[0])
    collection.add(documents=documents, ids=ids)
    print(f"[retriever] Loaded {len(documents)} docs into ChromaDB (one-time).")


def retrieve(ticket_text: str) -> list[dict]:
    collection = _get_collection()
    results = collection.query(query_texts=[ticket_text], n_results=TOP_K)
    chunks = []
    for source, text, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0],
    ):
        chunks.append({"source": source, "text": text, "distance": distance})
    return chunks
