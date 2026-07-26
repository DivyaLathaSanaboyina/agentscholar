"""
tasks.py  -  AgentScholar
─────────────────────────────────────────────────────────────────────────────
3-agent pipeline with:
  - Groq primary / Gemini fallback
  - Auto-switch on rate limit
  - Daily question counter (30/day)
  - Smart retry with exact wait times
"""

from __future__ import annotations
import json
import re
import time
from datetime import date
from pathlib import Path

from crewai import Crew, Process, Task
from dotenv import load_dotenv
from loguru import logger

import agents as agents_module
from agents import create_all_agents, switch_to_gemini, switch_to_groq, get_active_provider

load_dotenv()

# ── Daily question counter ────────────────────────────────────────────────────
COUNTER_FILE = Path("./daily_counter.json")
DAILY_LIMIT = 30


def get_daily_usage() -> dict:
    today = str(date.today())
    if COUNTER_FILE.exists():
        try:
            data = json.loads(COUNTER_FILE.read_text())
            if data.get("date") == today:
                return data
        except Exception:
            pass
    return {"date": today, "count": 0}


def increment_daily_usage() -> int:
    usage = get_daily_usage()
    usage["count"] += 1
    COUNTER_FILE.write_text(json.dumps(usage))
    return usage["count"]

# ── Question history persistence ──────────────────────────────────────────────
HISTORY_FILE = Path("./question_history.json")

def save_question_history(question: str, answer: str, provider: str) -> None:
    """Save question to persistent history file."""
    history = load_question_history()
    history.append({
        "question": question,
        "answer": answer,
        "provider": provider,
        "date": str(date.today()),
        "timestamp": __import__('datetime').datetime.now().strftime("%H:%M")
    })
    HISTORY_FILE.write_text(__import__('json').dumps(history, indent=2))

def load_question_history() -> list:
    """Load question history from disk."""
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text())
        except Exception:
            return []
    return []


def get_remaining_questions() -> int:
    usage = get_daily_usage()
    return max(0, DAILY_LIMIT - usage["count"])


def check_daily_limit() -> bool:
    return get_daily_usage()["count"] < DAILY_LIMIT


def run(self, question: str) -> str:
    if not check_daily_limit():
        usage = get_daily_usage()
        return (
            f"⚠️ Daily limit reached ({DAILY_LIMIT} questions/day).\n"
            f"Used today: {usage['count']}/{DAILY_LIMIT}\n"
            f"Your limit resets tomorrow at midnight."
        )

    if not question.strip():
        return "Error: Please provide a non-empty question."

    # ── rest of your existing code ──

# ── Task factories ────────────────────────────────────────────────────────────

def create_research_task(question: str, researcher_agent) -> Task:
    return Task(
        description=(
            f"Question: {question}\n\n"
            f"Search the knowledge base using vector_search tool. "
            f"Retrieve the 5 most relevant passages. "
            f"Also use document_summary with topic='general overview' to understand "
            f"the full scope of available content. "
            f"Return all passages verbatim with source file names."
        ),
        expected_output=(
            "All retrieved passages with source file citations. "
            "Organised by relevance. Include page numbers if available."
        ),
        agent=researcher_agent,
    )


def create_analysis_task(question: str, analyzer_agent, research_task: Task) -> Task:
    return Task(
        description=(
            f"Question: {question}\n\n"
            f"Using the retrieved evidence, write a DETAILED and COMPREHENSIVE answer.\n\n"
            f"Requirements:\n"
            f"1. Open with a direct answer to the question\n"
            f"2. Provide thorough explanation with context and examples from the documents\n"
            f"3. Use ## headers to organise if the answer is complex\n"
            f"4. Cite every key claim: [Source: filename]\n"
            f"5. Explain technical concepts clearly\n"
            f"6. Include implications and significance of findings\n"
            f"7. Note any limitations or gaps in the available information\n"
            f"Target length: 400-700 words for a thorough answer."
        ),
        expected_output=(
            "A detailed, comprehensive, well-structured answer of 400-700 words "
            "with source citations, headers where appropriate, and clear explanations."
        ),
        agent=analyzer_agent,
        context=[research_task],
    )


def create_fact_check_task(question: str, fact_checker_agent, analysis_task: Task) -> Task:
    return Task(
        description=(
            f"Question: {question}\n\n"
            f"Verify the main claims in the detailed answer.\n"
            f"1. Use fact_check tool for the 3 most important claims\n"
            f"2. Assign SUPPORTED/PARTIAL/UNSUPPORTED to each\n"
            f"3. Calculate overall confidence (0-100%)\n"
            f"4. Return the COMPLETE answer — preserve all detail\n\n"
            f"Output format:\n"
            f"## Verification Summary\n"
            f"- Claim 1: [verdict]\n"
            f"- Claim 2: [verdict]\n"
            f"- Overall Confidence: [X]%\n\n"
            f"## Final Answer\n"
            f"[paste the complete detailed answer here, correcting any unsupported claims]"
        ),
        expected_output=(
            "Verification Summary section followed by complete Final Answer section. "
            "The Final Answer must preserve all detail from the analysis."
        ),
        agent=fact_checker_agent,
        context=[analysis_task],
    )


# ── ResearchCrew ──────────────────────────────────────────────────────────────

class ResearchCrew:
    """
    3-agent research pipeline.
    Primary: Groq (fast, free)
    Fallback: Gemini (detailed, free, 1M tokens/day)
    """

    def __init__(self) -> None:
        logger.info("Initialising ResearchCrew ...")
        self._rebuild_agents()

    def _rebuild_agents(self) -> None:
        """Rebuild agents with current LLM provider."""
        self.agents = create_all_agents()

    def _build_crew(self, question: str) -> tuple:
        """Build tasks and crew for a question."""
        research_task = create_research_task(question, self.agents["researcher"])
        analysis_task = create_analysis_task(question, self.agents["analyzer"], research_task)
        fact_check_task = create_fact_check_task(question, self.agents["fact_checker"], analysis_task)

        crew = Crew(
            agents=list(self.agents.values()),
            tasks=[research_task, analysis_task, fact_check_task],
            process=Process.sequential,
            verbose=True,
        )
        return crew, [research_task, analysis_task, fact_check_task]

    def run(self, question: str) -> str:
        """
        Execute the pipeline.
        - Tries Groq first
        - Switches to Gemini on rate limit
        - Retries with smart wait times
        """
        if not check_daily_limit():
            usage = get_daily_usage()
            return (
                f"⚠️ Daily limit reached ({DAILY_LIMIT} questions/day).\n"
                f"Used today: {usage['count']}/{DAILY_LIMIT}\n"
                f"Your limit resets tomorrow at midnight."
            )

        if not question.strip():
            return "Error: Please provide a non-empty question."

        # Reset to Groq at start of each new question
        switch_to_groq()
        self._rebuild_agents()

        logger.info(f"Starting pipeline: '{question[:80]}...'")

        max_retries = 4
        used_gemini_fallback = False

        for attempt in range(max_retries):
            try:
                provider = get_active_provider()
                logger.info(f"Attempt {attempt + 1}/{max_retries} using {provider}")

                crew, _ = self._build_crew(question)
                result = crew.kickoff()
                final_answer = str(result) if result else "No answer generated."

                # Add provider info footer
                provider_note = (
                    "\n\n---\n*Answer generated using Gemini (Groq was rate limited)*"
                    if used_gemini_fallback else ""
                )

                count = increment_daily_usage()
                logger.info(f"Success via {provider}. Daily: {count}/{DAILY_LIMIT}")
                return final_answer + provider_note

            except Exception as e:
                error_str = str(e).lower()

                if "rate_limit" in error_str or "tokens per minute" in error_str:
                    # Try to parse exact wait time from error message
                    wait = 40
                    match = re.search(r'try again in (\d+\.?\d*)s', str(e))
                    if match:
                        wait = int(float(match.group(1))) + 3

                    # If Groq is rate limited and Gemini is available, switch
                    gemini_key = os.getenv("GEMINI_API_KEY", "")
                    if not used_gemini_fallback and gemini_key:
                        logger.warning(f"Groq rate limited. Switching to Gemini ...")
                        switch_to_gemini()
                        self._rebuild_agents()
                        used_gemini_fallback = True
                        time.sleep(2)  # Brief pause before retry
                        continue

                    # No Gemini available, wait and retry Groq
                    if attempt < max_retries - 1:
                        logger.warning(f"Rate limited. Waiting {wait}s ...")
                        time.sleep(wait)
                    else:
                        return (
                            f"⚠️ Rate limit reached on all providers.\n"
                            f"Please wait 1 minute and try again.\n"
                            f"Tip: Add GEMINI_API_KEY to .env for automatic fallback."
                        )
                else:
                    # Non-rate-limit error — raise immediately
                    raise

        return "Error: Could not complete after all retries. Please try again."


import os

if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel
    console = Console()
    console.rule("[bold cyan]AgentScholar - Pipeline Test")
    remaining = get_remaining_questions()
    console.print(f"Questions remaining today: [green]{remaining}/{DAILY_LIMIT}[/green]")
    crew = ResearchCrew()
    answer = crew.run("What is the main topic of the documents?")
    console.print(Panel(answer, title="[bold green]Final Answer", border_style="green"))