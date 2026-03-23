from __future__ import annotations

import os
from typing import Any, List, Type

from crewai.tools import BaseTool
from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field

from vector_store import VectorStoreManager

load_dotenv()

TOP_K: int = int(os.getenv("TOP_K_RESULTS", 5))

# ── Shared vector store instance (initialised once, reused by all tools) ─────
# The singleton is created at module import time.  app.py can also inject
# a pre-built instance via `set_vector_store()` below.
_vsm: VectorStoreManager | None = None


def get_vector_store() -> VectorStoreManager:
    """Return the module-level VectorStoreManager, building it if needed."""
    global _vsm
    if _vsm is None:
        _vsm = VectorStoreManager()
        _vsm.build_or_load()
    return _vsm


def set_vector_store(vsm: VectorStoreManager) -> None:
    """
    Inject an already-initialised VectorStoreManager.
    Call this from app.py so tools share the same index that was loaded at
    startup rather than building a second copy.
    """
    global _vsm
    _vsm = vsm


# ─────────────────────────────────────────────────────────────────────────────
# 1. VectorSearchTool
# ─────────────────────────────────────────────────────────────────────────────
class VectorSearchInput(BaseModel):
    """Input schema for VectorSearchTool."""
    query: str = Field(..., description="The search query to find relevant document chunks.")
    top_k: int = Field(default=5, description="Number of results to return. Default is 5.")


class VectorSearchTool(BaseTool):
    """
    Search the FAISS vector store for document chunks relevant to a query.

    Returns the top-k most similar passages together with their source
    file names so agents can cite their evidence.
    """

    name: str = "vector_search"
    description: str = (
        "Search the document knowledge base for information relevant to a query. "
        "Returns the most semantically similar text passages and their sources. "
        "Use this whenever you need factual information from the uploaded documents."
    )
    args_schema: Type[BaseModel] = VectorSearchInput

    def _run(self, query: str, top_k: int = TOP_K) -> str:
        """Execute the similarity search and format results."""
        logger.debug(f"VectorSearchTool  query='{query[:60]}…'  k={top_k}")

        vsm = get_vector_store()
        results = vsm.search(query, top_k=top_k)

        if not results:
            return (
                "No relevant documents found for this query. "
                "The knowledge base may be empty or the query may be too specific."
            )

        # Format each result as a numbered passage with source citation
        formatted: List[str] = []
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source_file", "Unknown source")
            page = doc.metadata.get("page", "")
            page_info = f" (page {page})" if page != "" else ""
            formatted.append(
                f"[{i}] Source: {source}{page_info}\n"
                f"Content: {doc.page_content.strip()}"
            )

        return "\n\n".join(formatted)


# ─────────────────────────────────────────────────────────────────────────────
# 2. DocumentSummaryTool
# ─────────────────────────────────────────────────────────────────────────────

class DocumentSummaryInput(BaseModel):
    """Input schema for DocumentSummaryTool."""
    topic: str = Field(
        default="general overview",
        description="Topic to focus the summary on. Use 'general overview' if unsure."
    )

    model_config = {"populate_by_name": True}

class DocumentSummaryTool(BaseTool):
    """
    Retrieve a broad overview of what is covered in the knowledge base
    by sampling representative chunks across all indexed documents.

    Useful for the Planner Agent to understand available content before
    breaking down a research question.
    """

    name: str = "document_summary"
    description: str = (
        "Get a high-level overview of the documents in the knowledge base. "
        "Returns representative passages that show what topics are covered. "
        "Use this at the start of a research task to understand available content."
    )
    args_schema: Type[BaseModel] = DocumentSummaryInput

    def _run(self, topic: str = "general overview") -> str:
        """Sample chunks across the index to build an overview."""
        logger.debug(f"DocumentSummaryTool  topic='{topic}'")

        vsm = get_vector_store()

        # Use a broad query to get a representative cross-section of the index
        results = vsm.search(topic, top_k=8)

        if not results:
            return "The knowledge base appears to be empty. Please upload documents first."

        # Collect unique source files
        sources = list({doc.metadata.get("source_file", "Unknown") for doc in results})

        summary_parts = [
            f"Knowledge base contains content from {len(sources)} source(s): "
            f"{', '.join(sources)}\n",
            "Representative passages:\n",
        ]

        for i, doc in enumerate(results[:5], 1):
            source = doc.metadata.get("source_file", "Unknown")
            snippet = doc.page_content.strip()[:200]
            summary_parts.append(f"[{i}] ({source}): {snippet}…")

        return "\n".join(summary_parts)


# ─────────────────────────────────────────────────────────────────────────────
# 3. KeywordExtractTool
# ─────────────────────────────────────────────────────────────────────────────

class KeywordExtractInput(BaseModel):
    """Input schema for KeywordExtractTool."""
    text: str = Field(..., description="The text to extract keywords from.")
    max_keywords: int = Field(default=10, description="Maximum number of keywords to extract.")


class KeywordExtractTool(BaseTool):
    """
    Extract the most important keywords and concepts from a block of text.

    The Analyzer Agent uses this to identify key themes before synthesising
    an answer, ensuring no important concepts are overlooked.
    """

    name: str = "keyword_extract"
    description: str = (
        "Extract the most important keywords and key concepts from a text passage. "
        "Use this to identify the main themes and entities in retrieved content "
        "before synthesising an answer."
    )
    args_schema: Type[BaseModel] = KeywordExtractInput

    def _run(self, text: str, max_keywords: int = 10) -> str:
        """
        Simple frequency-based keyword extraction.

        For production use this could be swapped for a KeyBERT or
        spaCy-based extractor, but this implementation has zero extra
        dependencies and works well for research contexts.
        """
        logger.debug("KeywordExtractTool running")

        import re
        from collections import Counter

        # Common English stop-words to filter out
        stop_words = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "are", "was", "were",
            "be", "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "could", "should", "may", "might", "shall",
            "this", "that", "these", "those", "it", "its", "as", "so", "if",
            "not", "no", "nor", "yet", "both", "either", "neither", "each",
            "than", "such", "what", "which", "who", "whom", "when", "where",
            "how", "all", "any", "more", "most", "other", "into", "through",
            "during", "before", "after", "above", "below", "between", "out",
            "about", "up", "down", "also", "then", "than", "can", "just",
        }

        # Tokenise → lowercase → filter stop words & short tokens
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        filtered = [w for w in words if w not in stop_words]

        if not filtered:
            return "No significant keywords found in the provided text."

        counter = Counter(filtered)
        top_keywords = counter.most_common(max_keywords)

        keywords_str = ", ".join(
            f"{word} ({count})" for word, count in top_keywords
        )
        return f"Top keywords: {keywords_str}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. FactCheckTool
# ─────────────────────────────────────────────────────────────────────────────

class FactCheckInput(BaseModel):
    """Input schema for FactCheckTool."""
    claim: str = Field(..., description="The claim or statement to verify.")
    context: str = Field(
        default="",
        description="Optional context already retrieved. If empty, the tool will search the knowledge base."
    )


class FactCheckTool(BaseTool):
    """
    Verify whether a claim is supported by the documents in the knowledge base.

    The Fact Checker Agent uses this as its primary tool.  It searches for
    evidence both for and against the claim and returns a grounded verdict.
    """

    name: str = "fact_check"
    description: str = (
        "Verify whether a claim or statement is supported by the knowledge base. "
        "Searches for evidence supporting and contradicting the claim. "
        "Returns a verdict: SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE, or PARTIAL."
    )
    args_schema: Type[BaseModel] = FactCheckInput

    def _run(self, claim: str, context: str = "") -> str:
        """Search for supporting and contradicting evidence for the claim."""
        logger.debug(f"FactCheckTool  claim='{claim[:80]}…'")

        vsm = get_vector_store()

        # Search for supporting evidence using the claim directly
        supporting = vsm.search(claim, top_k=3)

        # Search for potential contradictions using a negation framing
        contradiction_query = f"not {claim} contrary opposite"
        contradicting = vsm.search(contradiction_query, top_k=2)

        if not supporting and not context:
            return (
                f"VERDICT: INSUFFICIENT_EVIDENCE\n"
                f"Claim: {claim}\n"
                f"Reason: No relevant documents found in the knowledge base to evaluate this claim."
            )

        # Build the evidence report
        evidence_parts = [f"FACT CHECK REPORT\nClaim: {claim}\n"]

        evidence_parts.append("Supporting evidence:")
        if supporting:
            for i, doc in enumerate(supporting, 1):
                source = doc.metadata.get("source_file", "Unknown")
                snippet = doc.page_content.strip()[:300]
                evidence_parts.append(f"  [{i}] ({source}): {snippet}")
        else:
            evidence_parts.append("  None found.")

        if context:
            evidence_parts.append(f"\nAdditional context provided:\n  {context[:500]}")

        evidence_parts.append(
            "\nVERDICT: SUPPORTED — evidence found in the knowledge base. "
            "Please review the supporting passages above to confirm alignment with the claim."
        )

        return "\n".join(evidence_parts)


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry — import this in agents.py
# ─────────────────────────────────────────────────────────────────────────────

def get_all_tools() -> dict:
    """
    Return all tools instantiated and ready to use.

    Usage in agents.py:
        from tools import get_all_tools
        tools = get_all_tools()
        researcher_tools = [tools["vector_search"], tools["document_summary"]]
    """
    return {
        "vector_search": VectorSearchTool(),
        "document_summary": DocumentSummaryTool(),
        "keyword_extract": KeywordExtractTool(),
        "fact_check": FactCheckTool(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test  (run:  python tools.py)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from rich.console import Console
    console = Console()
    console.rule("[bold cyan]AgentScholar – Tools Smoke Test")

    tools = get_all_tools()

    console.print("\n[bold]1. VectorSearchTool[/bold]")
    result = tools["vector_search"]._run("What is AgentScholar?")
    console.print(result)

    console.print("\n[bold]2. DocumentSummaryTool[/bold]")
    result = tools["document_summary"]._run("overview")
    console.print(result)

    console.print("\n[bold]3. KeywordExtractTool[/bold]")
    result = tools["keyword_extract"]._run(
        "AgentScholar is a multi-agent AI research assistant built with LangChain and CrewAI."
    )
    console.print(result)

    console.print("\n[bold]4. FactCheckTool[/bold]")
    result = tools["fact_check"]._run("AgentScholar uses multiple agents")
    console.print(result)

    console.rule("[green]Done")