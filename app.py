"""
app.py  -  AgentScholar
Streamlit UI with Groq+Gemini dual provider, daily counter,
detailed answers, PDF export, and strict research-paper gating.
"""

from __future__ import annotations
import os
import json
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from loguru import logger

st.set_page_config(
    page_title="AgentScholar",
    page_icon="\U0001F393",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

from vector_store import VectorStoreManager
from tools import set_vector_store
from tasks import ResearchCrew, get_daily_usage, get_remaining_questions, DAILY_LIMIT

ALERT_SOUND_B64 = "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"

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./documents"))
REGISTRY_PATH = DOCUMENTS_DIR / ".valid_documents.json"


# ── Valid-document registry ────────────────────────────────────────────────
# Tracks which indexed files were actually confirmed as research papers.
# Answering is blocked unless at least one entry exists here.

def _load_registry() -> list[str]:
    if not REGISTRY_PATH.exists():
        return []
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_registry(names: list[str]) -> None:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(sorted(set(names)), indent=2), encoding="utf-8")


def _register_valid_document(name: str) -> None:
    names = _load_registry()
    if name not in names:
        names.append(name)
    _save_registry(names)


def _has_valid_documents() -> bool:
    return len(_load_registry()) > 0


def _revalidate_existing_documents() -> tuple[list[str], list[dict]]:
    """Scan files already sitting in DOCUMENTS_DIR (e.g. indexed before the
    registry existed) and validate each one that isn't registered yet.
    Returns (newly_verified_names, rejected_alerts)."""
    from paper_validator import validate_research_paper

    if not DOCUMENTS_DIR.exists():
        return [], []

    already = set(_load_registry())
    newly_verified: list[str] = []
    rejected: list[dict] = []

    for f in DOCUMENTS_DIR.iterdir():
        if not f.is_file() or f.name.startswith("."):
            continue
        if f.name in already:
            continue
        try:
            validation = validate_research_paper(str(f))
        except Exception as exc:
            rejected.append({"filename": f.name, "reason": f"Could not check file: {exc}"})
            continue
        if validation.is_valid:
            _register_valid_document(f.name)
            newly_verified.append(f.name)
        else:
            rejected.append({"filename": f.name, "reason": validation.reason})

    return newly_verified, rejected


def _clear_knowledge_base(vsm: VectorStoreManager) -> None:
    """Wipe indexed files, the registry, and rebuild an empty index."""
    if DOCUMENTS_DIR.exists():
        for f in DOCUMENTS_DIR.iterdir():
            if f.is_file():
                try:
                    f.unlink()
                except Exception:
                    pass
    _save_registry([])
    st.session_state["processed_uploads"] = set()
    vsm.build_or_load(force_rebuild=True)


def _init_session_state() -> None:
    defaults = {
        "vsm": None,
        "crew": None,
        "chat_history": [],
        "validation_alerts": [],
        "processed_uploads": set(),
        "history_loaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Load persisted history exactly once per session, not whenever the
    # in-memory list happens to be empty (e.g. right after Clear History).
    if not st.session_state.history_loaded:
        from tasks import load_question_history
        raw = load_question_history()
        st.session_state.chat_history = [
            (item["question"], item["answer"], item.get("provider", "Groq"))
            for item in raw
        ]
        st.session_state.history_loaded = True


def _get_vsm() -> VectorStoreManager:
    if st.session_state.vsm is None:
        with st.spinner("Loading vector store ..."):
            vsm = VectorStoreManager()
            vsm.build_or_load()
            st.session_state.vsm = vsm
            set_vector_store(vsm)
    return st.session_state.vsm


def _get_crew() -> ResearchCrew:
    if st.session_state.crew is None:
        with st.spinner("Initialising agents ..."):
            st.session_state.crew = ResearchCrew()
    return st.session_state.crew


# ── Styling ─────────────────────────────────────────────────────────────────

def _inject_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', 'Inter', sans-serif; }

    :root {
        --brand-1: #6366f1;
        --brand-2: #8b5cf6;
        --brand-3: #ec4899;
        --ink: #1e1b2e;
        --muted: #6b7280;
        --surface: #ffffff;
        --surface-soft: #f7f7fb;
        --border: #ececf3;
        --success: #10b981;
        --warn: #f59e0b;
        --danger: #ef4444;
    }

    .stApp { background: linear-gradient(180deg, #fafafc 0%, #f4f4fb 100%); }

    /* ── Hero header ─────────────────────────────────────────────── */
    .hero {
        position: relative;
        background: linear-gradient(120deg, #1e1b4b 0%, #4c1d95 45%, #6d28d9 100%);
        padding: 3rem 2.5rem;
        border-radius: 24px;
        margin-bottom: 1.8rem;
        text-align: center;
        overflow: hidden;
        box-shadow: 0 20px 60px -15px rgba(109, 40, 217, 0.4);
    }
    .hero::before {
        content: "";
        position: absolute; inset: 0;
        background:
            radial-gradient(circle at 15% 20%, rgba(255,255,255,0.12) 0%, transparent 40%),
            radial-gradient(circle at 85% 80%, rgba(236,72,153,0.2) 0%, transparent 45%);
    }
    .hero-badge {
        position: relative; z-index: 1;
        display: inline-block; padding: 0.35rem 1rem; border-radius: 999px;
        background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25);
        color: #e9d5ff; font-size: 0.76rem; font-weight: 600; letter-spacing: 0.04em;
        text-transform: uppercase; margin-bottom: 1rem;
        backdrop-filter: blur(6px);
    }
    .hero h1 {
        position: relative; z-index: 1;
        color: #fff; font-size: 2.5rem; margin: 0; font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero p {
        position: relative; z-index: 1;
        color: #d8d3f8; margin: 0.85rem auto 0; font-size: 1rem;
        max-width: 600px; line-height: 1.6;
    }
    .hero-pills {
        position: relative; z-index: 1;
        display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap;
        margin-top: 1.3rem;
    }
    .hero-pill {
        background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.2);
        color: #fff; padding: 0.32rem 0.85rem; border-radius: 999px; font-size: 0.8rem;
        font-weight: 500;
    }

    /* ── Cards ────────────────────────────────────────────────────── */
    .card {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 18px; padding: 1.6rem 1.8rem;
        box-shadow: 0 2px 10px rgba(30, 27, 46, 0.04);
        margin-bottom: 1.4rem;
    }
    .card-title {
        display: flex; align-items: center; gap: 0.6rem;
        font-size: 1.1rem; font-weight: 700; color: var(--ink);
        margin-bottom: 1rem;
    }

    /* ── Answer box ───────────────────────────────────────────────── */
    .answer-box {
        background: #0f0c1e;
        border: 1px solid #2e2a4a;
        border-left: 4px solid var(--brand-2);
        border-radius: 14px;
        padding: 1.8rem 2rem; margin-top: 1rem;
        line-height: 1.75; color: #ede9fe; font-size: 0.98rem;
        box-shadow: 0 10px 30px -10px rgba(76, 29, 149, 0.3);
    }
    .answer-box h2 { color: #c4b5fd; font-size: 1.12rem; margin-top: 1.1rem; }
    .answer-box h1 { color: #ddd6fe; }

    /* ── Badges ───────────────────────────────────────────────────── */
    .provider-badge {
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 0.3rem 0.85rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 700; margin-bottom: 0.6rem;
    }
    .badge-groq { background: #ecfdf5; color: #059669; border: 1px solid #a7f3d0; }
    .badge-gemini { background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; }

    .status-chip {
        display: inline-flex; align-items: center; gap: 0.4rem;
        padding: 0.3rem 0.7rem; border-radius: 10px; font-size: 0.82rem; font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .chip-ok { background: #ecfdf5; color: #059669; }
    .chip-bad { background: #fef2f2; color: #dc2626; }
    .chip-warn { background: #fffbeb; color: #b45309; }

    /* ── Counters ─────────────────────────────────────────────────── */
    .counter-good { color: var(--success); font-size: 1.7rem; font-weight: 800; }
    .counter-warn { color: var(--warn); font-size: 1.7rem; font-weight: 800; }
    .counter-bad  { color: var(--danger); font-size: 1.7rem; font-weight: 800; }

    /* ── Buttons ──────────────────────────────────────────────────── */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 12px !important;
        font-weight: 700 !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        border: none !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: translateY(-1px);
    }
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(120deg, var(--brand-1), var(--brand-2)) !important;
        color: #fff !important;
        box-shadow: 0 8px 20px -6px rgba(99, 102, 241, 0.55) !important;
    }

    /* ── Sidebar ──────────────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--ink); font-weight: 800;
    }

    /* ── Rejection / gate card ───────────────────────────────────── */
    .reject-card {
        background: linear-gradient(135deg, #fff1f2, #fee2e2);
        border: 1px solid #fecaca;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        color: #7f1d1d;
        margin: 1rem 0;
    }
    .reject-card b { color: #991b1b; }

    .gate-card {
        background: linear-gradient(135deg, #fffbeb, #fef3c7);
        border: 1px solid #fde68a;
        border-radius: 18px;
        padding: 2rem;
        text-align: center;
        color: #78350f;
    }
    .gate-card .icon { font-size: 2.4rem; margin-bottom: 0.6rem; }

    /* ── Toast popup ─────────────────────────────────────────────── */
    @keyframes toast-in {
        from { transform: translate(-50%, -24px); opacity: 0; }
        to   { transform: translate(-50%, 0); opacity: 1; }
    }
    .toast-alert {
        position: fixed; top: 22px; left: 50%;
        transform: translate(-50%, 0);
        z-index: 9999;
        min-width: 340px; max-width: 92vw;
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: #fff; padding: 1rem 1.4rem; border-radius: 14px;
        font-weight: 600; font-size: 0.92rem;
        display: flex; align-items: flex-start; gap: 0.7rem;
        box-shadow: 0 15px 40px -10px rgba(239, 68, 68, 0.65);
        animation: toast-in 0.3s ease-out;
    }
    .toast-alert .toast-icon { font-size: 1.4rem; line-height: 1; }
    .toast-alert .toast-title { font-weight: 800; margin-bottom: 0.15rem; display:block; }
    .toast-alert .toast-body { font-weight: 500; opacity: 0.95; }

    /* ── History cards ────────────────────────────────────────────── */
    div[data-testid="stExpander"] {
        border-radius: 14px !important;
        border: 1px solid var(--border) !important;
        overflow: hidden;
    }
    </style>
    """, unsafe_allow_html=True)


def _play_alert_sound() -> None:
    st.markdown(
        f"""
        <audio autoplay>
            <source src="data:audio/wav;base64,{ALERT_SOUND_B64}" type="audio/wav">
        </audio>
        """,
        unsafe_allow_html=True,
    )


def _render_pending_alerts() -> None:
    """Render blinking toast popups (with sound) for the last upload's
    rejected files, then clear them so they only show once."""
    alerts = st.session_state.get("validation_alerts", [])
    if not alerts:
        return

    _play_alert_sound()
    for a in alerts:
        st.markdown(
            f"""
            <div class="toast-alert">
                <div class="toast-icon">\u26A0\uFE0F</div>
                <div>
                    <span class="toast-title">Not a research paper: {a['filename']}</span>
                    <span class="toast-body">{a['reason']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.session_state.validation_alerts = []


# ── Sidebar ─────────────────────────────────────────────────────────────────

def _render_sidebar(vsm: VectorStoreManager) -> None:
    with st.sidebar:
        remaining = get_remaining_questions()
        usage = get_daily_usage()
        cls = "counter-good" if remaining > 10 else ("counter-warn" if remaining > 3 else "counter-bad")
        st.markdown("**\U0001F4CA Daily Usage**")
        st.markdown(
            f'<span class="{cls}">{remaining}</span> / {DAILY_LIMIT} questions remaining today',
            unsafe_allow_html=True
        )
        st.progress(usage["count"] / DAILY_LIMIT)

        st.divider()

        st.markdown("### \u2795 Add Documents")
        st.caption("Only genuine research papers (with Abstract, Methods, References, etc.) will be accepted. Files are checked and indexed automatically \u2014 no extra click needed.")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            processed = st.session_state.setdefault("processed_uploads", set())
            new_files = [uf for uf in uploaded_files if (uf.name, uf.size) not in processed]
            if new_files:
                for uf in new_files:
                    processed.add((uf.name, uf.size))
                _index_files(vsm, new_files)

        st.divider()
        st.markdown("### \U0001F504 Manage")
        if st.button("Rebuild Index", use_container_width=True):
            with st.spinner("Rebuilding ..."):
                vsm.build_or_load(force_rebuild=True)
                st.session_state.crew = None
            st.success("Done!")
            st.rerun()

        if st.button("\U0001F9F9 Clear Knowledge Base", use_container_width=True):
            with st.spinner("Wiping index and documents ..."):
                _clear_knowledge_base(vsm)
                st.session_state.crew = None
            st.success("Knowledge base cleared!")
            st.rerun()

        if st.button("\U0001F5D1\uFE0F Clear History", use_container_width=True):
            st.session_state.chat_history = []
            cleared_on_disk = False
            try:
                import tasks
                for fn_name in ("clear_question_history", "delete_question_history", "reset_question_history"):
                    fn = getattr(tasks, fn_name, None)
                    if callable(fn):
                        fn()
                        cleared_on_disk = True
                        break
            except Exception as exc:
                logger.warning(f"Could not clear persisted history: {exc}")
            if not cleared_on_disk:
                st.warning(
                    "Cleared for this session, but no clear function was found in "
                    "tasks.py \u2014 old history may reappear after an app restart."
                )
            st.rerun()

        if st.button("\U0001F50E Re-verify Existing Documents", use_container_width=True):
            with st.spinner("Re-checking files already in your library ..."):
                newly_verified, still_rejected = _revalidate_existing_documents()
            if newly_verified:
                st.success(f"\u2705 Verified {len(newly_verified)} existing file(s): {', '.join(newly_verified)}")
            if still_rejected:
                st.session_state.validation_alerts = still_rejected
            if not newly_verified and not still_rejected:
                st.info("No documents found in the library to check.")
            st.rerun()


def _index_files(vsm, uploaded_files) -> None:
    from paper_validator import validate_research_paper

    progress = st.progress(0, text="Indexing ...")
    indexed = 0
    rejected = []

    for i, uf in enumerate(uploaded_files):
        progress.progress(i / len(uploaded_files), text=f"Checking {uf.name} ...")
        try:
            suffix = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.getvalue())
                tmp_path = tmp.name

            validation = validate_research_paper(tmp_path)
            if not validation.is_valid:
                os.unlink(tmp_path)
                rejected.append({"filename": uf.name, "reason": validation.reason})
                continue

            vsm.ingest_file(tmp_path)
            os.unlink(tmp_path)
            dest = DOCUMENTS_DIR / uf.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(uf.getvalue())
            _register_valid_document(uf.name)
            indexed += 1
            st.success(f"\u2705 **{uf.name}** \u2014 research paper confirmed, indexed!")

        except Exception as exc:
            rejected.append({"filename": uf.name, "reason": f"Processing error: {exc}"})

    progress.progress(1.0, text="Done!")

    if rejected:
        st.session_state.validation_alerts = rejected

    if indexed:
        st.success(f"\u2705 Indexed {indexed} file(s)!")
        st.session_state.crew = None

    st.rerun()


# ── Main content ──────────────────────────────────────────────────────────

def _render_hero() -> None:
    st.markdown("""
    <div class="hero">
        <span class="hero-badge">Multi-Agent Research AI</span>
        <h1>\U0001F393 AgentScholar</h1>
        <p>Upload a real research paper and get detailed, fact-checked answers \u2014
        grounded strictly in your document, never guessed.</p>
        <div class="hero-pills">
            <span class="hero-pill">\U0001F50D Researcher</span>
            <span class="hero-pill">\U0001F9E0 Analyzer</span>
            <span class="hero-pill">\u2705 Fact Checker</span>
            <span class="hero-pill">\u26A1 Groq + Gemini</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _show_alert_popup(title: str, message: str) -> None:
    """Render a blinking, sound-alert popup immediately (no rerun needed) —
    used for anything that should interrupt the user with a quick, unmissable
    notice rather than a permanent on-page block."""
    _play_alert_sound()
    st.markdown(
        f"""
        <div class="toast-alert">
            <div class="toast-icon">\u26A0\uFE0F</div>
            <div>
                <span class="toast-title">{title}</span>
                <span class="toast-body">{message}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_main(vsm: VectorStoreManager) -> None:
    _render_hero()
    _render_pending_alerts()

    remaining = get_remaining_questions()
    if remaining == 0:
        st.error(f"Daily limit of {DAILY_LIMIT} questions reached. Resets tomorrow.")
        return

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">\U0001F4AC Ask a Research Question</div>', unsafe_allow_html=True)

    with st.form("question_form", clear_on_submit=True):
        question = st.text_area(
            "question",
            placeholder=(
                "e.g. What are the main findings in the uploaded paper?\n"
                "e.g. Explain the methodology used in this research.\n"
                "e.g. What conclusions did the authors reach?"
            ),
            height=100,
            label_visibility="collapsed",
        )
        col1, col2 = st.columns([4, 1])
        with col1:
            st.caption(f"\U0001F4A1 {remaining} questions remaining \u00b7 Detailed answers \u00b7 PDF export available")
        with col2:
            submitted = st.form_submit_button("\U0001F680 Research", use_container_width=True, type="primary")

    if submitted and question.strip():
        stats = vsm.get_index_stats()
        if stats.get("total_vectors", 0) == 0:
            _show_alert_popup(
                "Knowledge base is empty",
                "Upload a research paper from the sidebar before asking a question.",
            )
        elif not _has_valid_documents():
            _show_alert_popup(
                "No verified research paper",
                "This isn't answerable yet \u2014 upload a genuine academic paper "
                "(with Abstract, Methods, Results, References) before asking.",
            )
        else:
            _run_research(question.strip())
    elif submitted:
        st.warning("Please enter a question.")

    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.chat_history:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card-title">\U0001F4D6 Research History ({len(st.session_state.chat_history)} questions)</div>',
            unsafe_allow_html=True,
        )
        for i, (q, a, provider) in enumerate(reversed(st.session_state.chat_history)):
            badge_cls = "badge-gemini" if "gemini" in provider.lower() else "badge-groq"
            with st.expander(f"Q: {q[:80]}{'...' if len(q) > 80 else ''}", expanded=(i == 0)):
                st.markdown(
                    f'<span class="provider-badge {badge_cls}">via {provider}</span>',
                    unsafe_allow_html=True
                )
                st.markdown(a)
                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "\U0001F4BE Download TXT",
                        data=f"Q: {q}\n\nA:\n{a}",
                        file_name=f"answer_{i+1}.txt",
                        key=f"dl_txt_{i}",
                        use_container_width=True,
                    )
                with dl_col2:
                    if st.button("\U0001F4C4 Export PDF", key=f"pdf_btn_{i}", use_container_width=True):
                        _export_pdf(q, a, key_suffix=str(i))
        st.markdown('</div>', unsafe_allow_html=True)


def _export_pdf(question: str, answer: str, key_suffix: str = "") -> None:
    try:
        from export import generate_pdf_report
        with st.spinner("Generating PDF report ..."):
            pdf_path = generate_pdf_report(question, answer)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="\u2B07\uFE0F Download PDF Report",
                data=f.read(),
                file_name=Path(pdf_path).name,
                mime="application/pdf",
                key=f"pdf_dl_{key_suffix}",
            )
        st.success("\u2705 PDF ready!")
    except ImportError:
        st.error("Run `pip install fpdf2` to enable PDF export.")
    except Exception as exc:
        st.error(f"PDF generation failed: {exc}")


def _friendly_error_message(exc: Exception) -> tuple[str, str]:
    """Translate raw provider exceptions into a short, human title + message.
    Both AI providers used here are free-tier, so quota/rate-limit errors are
    expected occasionally \u2014 they shouldn't look like a crash."""
    text = str(exc)
    lower = text.lower()

    if "resource_exhausted" in lower or "429" in text or "quota" in lower:
        if "gemini" in lower or "generativelanguage" in lower:
            return (
                "Gemini's free daily limit is reached",
                "Google's free tier caps requests per day. Groq (primary) is "
                "unaffected \u2014 try again in a minute, or simply retry; it "
                "usually recovers quickly. Gemini's own quota resets at "
                "midnight Pacific Time.",
            )
        return (
            "Groq's free rate limit is reached",
            "Groq's free tier briefly limits how many requests can run per "
            "minute. This clears fast \u2014 wait about a minute and try again.",
        )

    if "getaddrinfo failed" in lower or "connection" in lower or "timeout" in lower or "timed out" in lower:
        return (
            "Network connection issue",
            "Couldn't reach the AI provider \u2014 this is usually a brief "
            "internet or DNS hiccup, not a problem with your setup. "
            "Please try again in a moment.",
        )

    if "not_found" in lower or "404" in text:
        return (
            "AI model temporarily unavailable",
            "One of the configured AI models isn't reachable right now. "
            "Please try again shortly.",
        )

    return (
        "Something went wrong",
        f"{text[:220]}{'...' if len(text) > 220 else ''}",
    )


def _run_research(question: str) -> None:
    from agents import get_active_provider
    crew = _get_crew()

    status = st.empty()
    status.info("\U0001F50D Researcher \u2192 \U0001F9E0 Analyzer \u2192 \u2705 Fact Checker ... (30\u201390 seconds)")

    with st.spinner("Agents collaborating \u2014 detailed answer incoming ..."):
        try:
            answer = crew.run(question)
            provider = get_active_provider()
        except Exception as exc:
            status.empty()
            title, message = _friendly_error_message(exc)
            _show_alert_popup(title, message)
            return

    status.empty()
    provider_display = "Gemini" if "gemini" in answer.lower() else "Groq"

    st.markdown("### \u2705 Research Complete")
    badge_cls = "badge-gemini" if provider_display == "Gemini" else "badge-groq"
    st.markdown(
        f'<span class="provider-badge {badge_cls}">Answer generated via {provider_display}</span>',
        unsafe_allow_html=True
    )
    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="\U0001F4BE Download TXT",
            data=f"Question: {question}\n\nAnswer:\n{answer}",
            file_name="agentscholar_answer.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with dl_col2:
        if st.button("\U0001F4C4 Export as PDF", use_container_width=True):
            _export_pdf(question, answer, key_suffix="main")

    st.session_state.chat_history.append((question, answer, provider_display))
    from tasks import save_question_history
    save_question_history(question, answer, provider_display)
    st.rerun()


def main() -> None:
    _init_session_state()
    _inject_css()

    groq_key = os.getenv("GROQ_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if (not groq_key or "your" in groq_key.lower()) and (not gemini_key or "your" in gemini_key.lower()):
        st.error("No API keys configured. Add GROQ_API_KEY and/or GEMINI_API_KEY to .env")
        st.stop()

    vsm = _get_vsm()
    _render_sidebar(vsm)
    _render_main(vsm)


if __name__ == "__main__":
    main()