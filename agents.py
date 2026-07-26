"""
agents.py  -  AgentScholar
─────────────────────────────────────────────────────────────────────────────
Dual-LLM strategy:
  Primary   → Groq  (llama-3.3-70b-versatile)  fast, free, 18k TPM
  Fallback  → Google Gemini (gemini-flash-latest)  free, auto-updating alias

When Groq hits a rate limit, agents automatically switch to Gemini
so users always get a detailed answer without errors.
"""

from __future__ import annotations
import os
import time
from crewai import Agent, LLM
from dotenv import load_dotenv
from loguru import logger
from tools import get_all_tools

load_dotenv()

os.environ["CREWAI_DISABLE_DEFAULT_TOOLS"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

_TEMPERATURE: float = float(os.getenv("AGENT_TEMPERATURE", 0.1))
_GROQ_KEY: str = os.getenv("GROQ_API_KEY", "")
_GEMINI_KEY: str = os.getenv("GEMINI_API_KEY", "")

# Track which LLM is currently active
_use_gemini: bool = False


def _get_groq_llm() -> LLM:
    """Groq - fast free tier, 18k tokens/min."""
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=_GROQ_KEY,
        temperature=_TEMPERATURE,
        max_tokens=2048,
        max_retries=2,
    )


def _get_gemini_llm() -> LLM:
    """Gemini Flash-Lite - free tier's most generous model by far
    (roughly 1,000-1,500 requests/day vs ~20/day on newer paid-tier
    Flash models that 'latest' aliases can resolve to)."""
    return LLM(
        model="gemini/gemini-2.5-flash-lite",
        api_key=_GEMINI_KEY,
        temperature=_TEMPERATURE,
        max_tokens=2048,
        max_retries=2,
    )


def _get_llm() -> LLM:
    """
    Return the best available LLM.
    Uses Groq by default, falls back to Gemini if rate limited.
    """
    global _use_gemini

    if _use_gemini and _GEMINI_KEY:
        logger.info("Using Gemini (Groq rate limited)")
        return _get_gemini_llm()

    if not _GROQ_KEY:
        if _GEMINI_KEY:
            logger.info("No Groq key found, using Gemini")
            return _get_gemini_llm()
        raise ValueError("No API key found. Set GROQ_API_KEY or GEMINI_API_KEY in .env")

    return _get_groq_llm()


def switch_to_gemini() -> None:
    """Called by tasks.py when Groq rate limit is hit."""
    global _use_gemini
    if _GEMINI_KEY:
        _use_gemini = True
        logger.warning("Switched to Gemini due to Groq rate limit")
    else:
        logger.warning("Groq rate limited but no GEMINI_API_KEY set in .env")


def switch_to_groq() -> None:
    """Reset back to Groq (called at start of each new question)."""
    global _use_gemini
    _use_gemini = False


def get_active_provider() -> str:
    """Return which provider is currently active."""
    return "Gemini" if _use_gemini else "Groq"


# ── Agent definitions ─────────────────────────────────────────────────────────

def create_researcher_agent() -> Agent:
    """Searches the knowledge base and retrieves evidence."""
    tools = get_all_tools()
    logger.debug("Creating ResearcherAgent")
    return Agent(
        role="Research Agent",
        goal=(
            "Search the knowledge base thoroughly and retrieve the most relevant "
            "passages to answer the user's question. Return detailed passages "
            "with exact source file citations."
        ),
        backstory=(
            "You are a precise and thorough research agent specialising in "
            "document retrieval. You search exhaustively and always cite your "
            "sources. You never fabricate information."
        ),
        tools=[tools["vector_search"], tools["document_summary"]],
        llm=_get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=4,
        max_rpm=3,
    )


def create_analyzer_agent() -> Agent:
    """Synthesises evidence into a detailed, well-structured answer."""
    tools = get_all_tools()
    logger.debug("Creating AnalyzerAgent")
    return Agent(
        role="Analysis and Writing Agent",
        goal=(
            "Analyse the retrieved evidence thoroughly and write a detailed, "
            "comprehensive answer. Your answer must: "
            "(1) Directly address the question in the opening paragraph, "
            "(2) Provide in-depth explanation with supporting details, "
            "(3) Use clear headers (##) to organise complex answers, "
            "(4) Include inline citations [Source: filename], "
            "(5) Explain concepts clearly for a non-specialist audience, "
            "(6) Be 300-600 words for thorough coverage."
        ),
        backstory=(
            "You are an expert research analyst and science communicator. "
            "You write detailed, well-structured answers that are both "
            "comprehensive and easy to understand. You never give vague or "
            "superficial answers — you always explain the 'why' and 'how', "
            "not just the 'what'. You cite every key claim with its source."
        ),
        tools=[tools["keyword_extract"]],
        llm=_get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=4,
        max_rpm=3,
    )


def create_fact_checker_agent() -> Agent:
    """Validates claims and returns the final verified answer."""
    tools = get_all_tools()
    logger.debug("Creating FactCheckerAgent")
    return Agent(
        role="Fact Checker",
        goal=(
            "Verify the main claims in the answer against the knowledge base. "
            "For each major claim assign SUPPORTED/PARTIAL/UNSUPPORTED. "
            "Then return the COMPLETE FINAL ANSWER — do not shorten it. "
            "Format output as:\n"
            "## Verification Summary\n"
            "[claim verdicts and confidence score]\n\n"
            "## Final Answer\n"
            "[complete detailed answer from the analyzer]\n\n"
            "IMPORTANT: when calling a tool, call it ONE claim at a time with "
            "a single valid JSON object as the action input — never bundle "
            "multiple claims or tool calls into one action."
        ),
        backstory=(
            "You are a rigorous fact-checker who verifies claims against source "
            "documents. You always preserve the full detail of verified answers "
            "and only correct or caveat claims that are unsupported. You are "
            "careful and methodical about tool call formatting, checking one "
            "claim per tool call."
        ),
        tools=[tools["fact_check"]],
        llm=_get_llm(),
        verbose=True,
        allow_delegation=False,
        max_iter=6,
        max_rpm=3,
    )


def create_all_agents() -> dict:
    """Create all agents with the current best available LLM."""
    return {
        "researcher": create_researcher_agent(),
        "analyzer":   create_analyzer_agent(),
        "fact_checker": create_fact_checker_agent(),
    }


if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table
    console = Console()
    console.rule("[bold cyan]AgentScholar - Agents Smoke Test")
    console.print(f"Active provider: [green]{get_active_provider()}[/green]")
    console.print(f"Groq key set: [{'green]YES' if _GROQ_KEY else 'red]NO'}[/]")
    console.print(f"Gemini key set: [{'green]YES' if _GEMINI_KEY else 'yellow]NO (optional)'}[/]")
    agents = create_all_agents()
    table = Table(title="Registered Agents", header_style="bold magenta")
    table.add_column("Key", style="cyan")
    table.add_column("Role", style="green")
    table.add_column("Tools", style="yellow")
    for key, agent in agents.items():
        tool_names = ", ".join(t.name for t in agent.tools) if agent.tools else "none"
        table.add_row(key, agent.role, tool_names)
    console.print(table)
    console.rule("[green]Done")