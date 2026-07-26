"""
vector_store.py  –  AgentScholar
─────────────────────────────────────────────────────────────────────────────
Handles ALL document ingestion and vector-store operations:

  1. Load PDF / TXT / DOCX files from the documents directory.
  2. Split them into overlapping chunks.
  3. Embed each chunk with a local Sentence-Transformer model
     (no OpenAI quota consumed at ingestion time).
  4. Store / update a FAISS index on disk for fast similarity search.
  5. Expose a high-level `VectorStoreManager` used by agents and the UI.

Design decisions
─────────────────
• We use `sentence-transformers` for embeddings so that ingestion is
  completely free and works offline.  Only inference (agent LLM calls)
  hits the OpenAI API.
• The FAISS index is persisted to disk so it survives app restarts.
• `VectorStoreManager` is a singleton-friendly class: instantiate once in
  app.py and pass it around.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from loguru import logger

# LangChain document loaders & splitters
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain FAISS wrapper (thin layer over the raw faiss-cpu library)
from langchain_community.vectorstores import FAISS

# HuggingFace embeddings – runs locally, no API key needed
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.documents import Document

# run once, locally
from sentence_transformers import SentenceTransformer
SentenceTransformer("all-MiniLM-L6-v2")  # caches to ~/.cache/huggingface

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "./faiss_index")
DOCUMENTS_DIR: str = os.getenv("DOCUMENTS_DIR", "./documents")
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 64))
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", 5))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_embeddings() -> HuggingFaceEmbeddings:
    """
    Instantiate the local Sentence-Transformer embedding model.

    The model is downloaded from HuggingFace Hub on the first run and
    cached locally (usually at ~/.cache/huggingface/).  Subsequent runs
    are instant.
    """
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        # Normalise embeddings → cosine similarity == dot-product
        encode_kwargs={"normalize_embeddings": True},
    )


def _load_documents_from_dir(directory: str) -> List[Document]:
    """
    Recursively load all supported documents from *directory*.

    Supported formats:
      • .pdf   – PyPDFLoader  (page-level extraction)
      • .txt   – TextLoader
      • .docx  – Docx2txtLoader

    Returns a flat list of LangChain Document objects, each carrying the
    source path and (for PDFs) the page number in its metadata.
    """
    docs: List[Document] = []
    directory_path = Path(directory)

    if not directory_path.exists():
        logger.warning(f"Documents directory does not exist: {directory}")
        directory_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created empty documents directory: {directory}")
        return docs

    # Collect all files with supported extensions
    supported = {".pdf", ".txt", ".docx"}
    files = [f for f in directory_path.rglob("*") if f.suffix.lower() in supported]

    if not files:
        logger.warning(f"No supported documents found in {directory}")
        return docs

    logger.info(f"Found {len(files)} document(s) to load …")

    for file_path in files:
        try:
            ext = file_path.suffix.lower()
            loader_map = {
                ".pdf": PyPDFLoader,
                ".txt": TextLoader,
                ".docx": Docx2txtLoader,
            }
            loader = loader_map[ext](str(file_path))
            loaded = loader.load()

            # Stamp each chunk with the originating filename for citations
            for doc in loaded:
                doc.metadata["source_file"] = file_path.name

            docs.extend(loaded)
            logger.info(f"  ✓ Loaded {len(loaded)} page(s)/section(s) from {file_path.name}")

        except Exception as exc:
            logger.error(f"  ✗ Failed to load {file_path.name}: {exc}")

    return docs


def _split_documents(documents: List[Document]) -> List[Document]:
    """
    Split each Document into smaller, overlapping chunks.

    RecursiveCharacterTextSplitter tries to split on paragraph breaks,
    then sentences, then words – preserving semantic coherence as much
    as possible before falling back to hard character splits.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Separators tried in order; fall through to next if chunk still too large
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunk(s) (size≈{CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# VectorStoreManager
# ─────────────────────────────────────────────────────────────────────────────

class VectorStoreManager:
    """
    Central interface for all vector-store operations in AgentScholar.

    Typical lifecycle
    ─────────────────
    vsm = VectorStoreManager()
    vsm.build_or_load()        # call once at startup
    results = vsm.search("What is transformer attention?")
    """

    def __init__(
        self,
        documents_dir: str = DOCUMENTS_DIR,
        index_path: str = FAISS_INDEX_PATH,
        top_k: int = TOP_K_RESULTS,
    ) -> None:
        self.documents_dir = documents_dir
        self.index_path = index_path
        self.top_k = top_k

        # Embeddings are shared across build & query
        self.embeddings: HuggingFaceEmbeddings = _build_embeddings()

        # Will be populated by build_or_load()
        self.vector_store: Optional[FAISS] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def build_or_load(self, force_rebuild: bool = False) -> None:
        """
        Primary entry point.

        1. If a persisted FAISS index exists on disk AND force_rebuild is
           False → load it (fast, ~milliseconds).
        2. Otherwise → ingest documents, embed them, and save a new index.

        Pass force_rebuild=True when you've added new documents to the
        `documents/` directory and want them indexed.
        """
        index_dir = Path(self.index_path)

        if index_dir.exists() and not force_rebuild:
            logger.info(f"Loading existing FAISS index from {self.index_path} …")
            self._load_index()
        else:
            logger.info("Building new FAISS index from documents …")
            self._build_index()

    def search(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        Similarity search: return the *top_k* most relevant chunks for *query*.

        Returns an empty list (not an exception) if the store is empty or
        uninitialized so that agents can handle it gracefully.
        """
        if self.vector_store is None:
            logger.error("Vector store is not initialized. Call build_or_load() first.")
            return []

        k = top_k or self.top_k
        logger.debug(f"Searching vector store  query='{query[:80]}…'  k={k}")

        try:
            results = self.vector_store.similarity_search(query, k=k)
            logger.debug(f"Retrieved {len(results)} chunk(s)")
            return results
        except Exception as exc:
            logger.error(f"Vector store search failed: {exc}")
            return []

    def search_with_scores(
        self, query: str, top_k: Optional[int] = None
    ) -> List[tuple[Document, float]]:
        """
        Like `search()` but also returns a relevance score (L2 distance)
        alongside each document.  Lower score = more similar.
        """
        if self.vector_store is None:
            logger.error("Vector store is not initialized.")
            return []

        k = top_k or self.top_k
        return self.vector_store.similarity_search_with_score(query, k=k)

    def add_documents(self, documents: List[Document]) -> None:
        """
        Incrementally add new pre-loaded Documents to the existing index.

        Useful for adding a single freshly-uploaded file without rebuilding
        the entire index.  The updated index is persisted to disk.
        """
        if self.vector_store is None:
            logger.warning("Vector store not yet initialized; creating new index.")
            chunks = _split_documents(documents)
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            chunks = _split_documents(documents)
            self.vector_store.add_documents(chunks)
            logger.info(f"Added {len(chunks)} chunk(s) to existing index")

        self._save_index()

    def ingest_file(self, file_path: str) -> int:
        """
        Load, chunk, embed, and index a single file.

        Returns the number of chunks added.
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        loader_map = {
            ".pdf": PyPDFLoader,
            ".txt": TextLoader,
            ".docx": Docx2txtLoader,
        }

        if ext not in loader_map:
            raise ValueError(f"Unsupported file type: {ext}")

        loader = loader_map[ext](str(path))
        raw_docs = loader.load()

        for doc in raw_docs:
            doc.metadata["source_file"] = path.name

        chunks = _split_documents(raw_docs)

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vector_store.add_documents(chunks)

        self._save_index()
        logger.info(f"Ingested '{path.name}' → {len(chunks)} chunk(s)")
        return len(chunks)

    def get_index_stats(self) -> dict:
        """
        Return basic statistics about the current index for the UI dashboard.
        """
        if self.vector_store is None:
            return {"status": "uninitialized", "total_vectors": 0}

        try:
            total = self.vector_store.index.ntotal
        except Exception:
            total = "unknown"

        return {
            "status": "ready",
            "total_vectors": total,
            "index_path": self.index_path,
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        }

    def as_retriever(self, top_k: Optional[int] = None):
        """
        Return a LangChain-compatible Retriever object so that agents can
        plug this store directly into LangChain chains if needed.
        """
        if self.vector_store is None:
            raise RuntimeError("Vector store is not initialized. Call build_or_load() first.")

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k or self.top_k},
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_index(self) -> None:
        """Load documents → chunk → embed → build FAISS index → persist."""
        start = time.perf_counter()

        raw_docs = _load_documents_from_dir(self.documents_dir)

        if not raw_docs:
            logger.warning(
                "No documents found – creating an empty placeholder index. "
                "Add .pdf/.txt/.docx files to the documents/ directory and "
                "call build_or_load(force_rebuild=True) to index them."
            )
            # Create a minimal index with a placeholder so FAISS doesn't crash
            placeholder = Document(
                page_content="[No documents loaded. Please add documents to the documents/ directory.]",
                metadata={"source_file": "placeholder"},
            )
            self.vector_store = FAISS.from_documents([placeholder], self.embeddings)
        else:
            chunks = _split_documents(raw_docs)
            logger.info("Embedding chunks – this may take a minute on first run …")
            self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        self._save_index()
        elapsed = time.perf_counter() - start
        logger.info(f"Index built in {elapsed:.1f}s  |  {self.vector_store.index.ntotal} vectors")

    def _save_index(self) -> None:
        """Persist the FAISS index to disk."""
        if self.vector_store is None:
            return
        Path(self.index_path).mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(self.index_path)
        logger.info(f"FAISS index saved → {self.index_path}")

    def _load_index(self) -> None:
        """Load a previously saved FAISS index from disk."""
        try:
            self.vector_store = FAISS.load_local(
                self.index_path,
                self.embeddings,
                # Required safety flag for LangChain ≥ 0.2
                allow_dangerous_deserialization=True,
            )
            total = self.vector_store.index.ntotal
            logger.info(f"FAISS index loaded  |  {total} vectors")
        except Exception as exc:
            logger.error(f"Could not load index: {exc}  – rebuilding from scratch.")
            self._build_index()


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke-test  (run:  python vector_store.py)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.rule("[bold cyan]AgentScholar – VectorStore Smoke Test")

    vsm = VectorStoreManager()
    vsm.build_or_load()

    stats = vsm.get_index_stats()
    table = Table(title="Index Statistics", show_header=True, header_style="bold magenta")
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="green")
    for k, v in stats.items():
        table.add_row(str(k), str(v))
    console.print(table)

    # Run a test query
    test_query = "What is the main topic of the documents?"
    console.print(f"\n[bold]Test query:[/bold] {test_query}")
    results = vsm.search(test_query, top_k=3)
    for i, doc in enumerate(results, 1):
        console.print(f"\n[bold cyan]Result {i}[/bold cyan] – {doc.metadata.get('source_file', 'N/A')}")
        console.print(doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""))

    console.rule("[green]Done")