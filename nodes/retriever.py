"""
Node 2: The Retriever.

Its ONE job: given a ticket, find the most relevant chunks from the knowledge
base (the docs/ folder), so a later node can write a reply GROUNDED in real docs
instead of making things up.

This is the one node that is NOT pure LLM. It does semantic search with
ChromaDB -- the exact thing you watched in demo_chromadb.py, now pointed at a
real set of support docs and saved to disk so we don't re-embed every run.

The flow:
  1. On first use, load every file in docs/ into ChromaDB (embed + store).
  2. On later runs, reuse the saved store on disk (fast, no re-embedding).
  3. For a given ticket, ask ChromaDB for the closest chunks and return them.
"""

import os
import glob

import chromadb

# Where the docs live, and where the vector store is saved on disk.
DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
COLLECTION_NAME = "support_docs"

# How many chunks to return per ticket.
TOP_K = 3


def _get_collection():
    """
    Get the ChromaDB collection, building it from docs/ the first time.

    We use a PersistentClient so the embeddings are saved to disk (CHROMA_DIR).
    The first run embeds every doc (slow, one time). Later runs just open the
    saved store -- so we only pay the embedding cost once.
    """
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # get_or_create: if the collection already exists on disk, reuse it.
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # If it's empty, this is a first run -- load the docs into it.
    if collection.count() == 0:
        _load_docs_into(collection)

    return collection


def _load_docs_into(collection):
    """
    Read every .md file in docs/ and add it to the collection.

    For simplicity we treat each file as one chunk. (In a bigger system you'd
    split long docs into smaller chunks -- something we can add later. For a
    small support corpus, one-file-per-chunk retrieves fine.)
    """
    doc_paths = glob.glob(os.path.join(DOCS_DIR, "*.md"))

    documents = []
    ids = []
    for path in doc_paths:
        with open(path, "r") as f:
            documents.append(f.read())
        # Use the filename (without extension) as the id, e.g. "refunds".
        ids.append(os.path.splitext(os.path.basename(path))[0])

    collection.add(documents=documents, ids=ids)
    print(f"[retriever] Loaded {len(documents)} docs into ChromaDB (one-time).")


def retrieve(ticket_text: str) -> list[dict]:
    """
    Find the most relevant doc chunks for a ticket.

    Input:  the raw ticket text (a string).
    Output: a list of dicts, each {"source": str, "text": str, "distance": float},
            ordered closest-first. This is what the Drafter will later use as its
            source of truth.
    """
    collection = _get_collection()

    results = collection.query(query_texts=[ticket_text], n_results=TOP_K)

    # ChromaDB returns parallel lists wrapped one level deep (one per query).
    # We sent one query, so we read index [0] of each.
    chunks = []
    for source, text, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0],
    ):
        chunks.append({"source": source, "text": text, "distance": distance})

    return chunks
