"""
app.py  -  AgentScholar
Streamlit UI with Groq+Gemini dual provider, daily counter,
detailed answers, and PDF export.
"""

from __future__ import annotations
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from loguru import logger

st.set_page_config(
    page_title="AgentScholar",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

from vector_store import VectorStoreManager
from tools import set_vector_store
from tasks import ResearchCrew, get_daily_usage, get_remaining_questions, DAILY_LIMIT


def _init_session_state() -> None:
    defaults = {"vsm": None, "crew": None, "chat_history": []}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Load persisted history on first run
    if not st.session_state.chat_history:
        from tasks import load_question_history
        raw = load_question_history()
        st.session_state.chat_history = [
            (item["question"], item["answer"], item.get("provider", "Groq"))
            for item in raw
        ]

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


def _inject_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .agent-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem; border-radius: 16px;
        margin-bottom: 2rem; text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    }
    .agent-header h1 { color: #fff; font-size: 2.4rem; margin: 0; font-weight: 700; }
    .agent-header p { color: #a0c4ff; margin: 0.6rem 0 0 0; font-size: 0.95rem; }
    .answer-box {
        background: #0d1117; border: 1px solid #30363d;
        border-left: 4px solid #58a6ff; border-radius: 10px;
        padding: 1.8rem; margin-top: 1rem; line-height: 1.7; color: #e6edf3;
    }
    .provider-badge {
        display: inline-block; padding: 0.2rem 0.7rem;
        border-radius: 20px; font-size: 0.78rem; font-weight: 600; margin-bottom: 0.5rem;
    }
    .badge-groq { background: #1a3a2a; color: #3fb950; border: 1px solid #2ea043; }
    .badge-gemini { background: #1a2a3a; color: #58a6ff; border: 1px solid #388bfd; }
    .counter-good { color: #3fb950; font-size: 1.6rem; font-weight: 700; }
    .counter-warn { color: #d29922; font-size: 1.6rem; font-weight: 700; }
    .counter-bad  { color: #f85149; font-size: 1.6rem; font-weight: 700; }
    </style>
    """, unsafe_allow_html=True)


def _render_sidebar(vsm: VectorStoreManager) -> None:
    with st.sidebar:
        st.markdown("## 📚 Knowledge Base")
        stats = vsm.get_index_stats()
        col1, col2 = st.columns(2)
        col1.metric("Vectors", stats.get("total_vectors", 0))
        col2.metric("Status", stats.get("status", "—").upper())
        st.caption(f"Embedding: `{stats.get('embedding_model', '—')}`")

        st.divider()

        # Daily counter
        remaining = get_remaining_questions()
        usage = get_daily_usage()
        cls = "counter-good" if remaining > 10 else ("counter-warn" if remaining > 3 else "counter-bad")
        st.markdown("**📊 Daily Usage**")
        st.markdown(
            f'<span class="{cls}">{remaining}</span> / {DAILY_LIMIT} questions remaining today',
            unsafe_allow_html=True
        )
        st.progress(usage["count"] / DAILY_LIMIT)

        st.divider()

        # Provider status
        groq_key = os.getenv("GROQ_API_KEY", "")
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        st.markdown("**🤖 AI Providers**")
        st.markdown("✅ Groq (primary)" if groq_key and "your" not in groq_key.lower() else "❌ Groq")
        st.markdown("✅ Gemini (fallback)" if gemini_key and "your" not in gemini_key.lower() else "⚠️ Gemini (add GEMINI_API_KEY)")

        st.divider()

        st.markdown("### ➕ Add Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or DOCX",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            if st.button("📥 Index Uploaded Files", use_container_width=True):
                _index_files(vsm, uploaded_files)

        st.divider()
        st.markdown("### 🔄 Manage")
        if st.button("Rebuild Index", use_container_width=True):
            with st.spinner("Rebuilding ..."):
                vsm.build_or_load(force_rebuild=True)
                st.session_state.crew = None
            st.success("Done!")
            st.rerun()

        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        st.divider()
        st.markdown("### 🔬 Pipeline")
        st.markdown("🔍 **Researcher** — Retrieves evidence")
        st.markdown("🧠 **Analyzer** — Writes detailed answer")
        st.markdown("✅ **Fact Checker** — Validates & finalises")
        st.divider()
        st.markdown("### 🌐 REST API")
        st.markdown("Run `python api.py` then visit:")
        st.code("http://localhost:8000/docs", language=None)


def _index_files(vsm, uploaded_files) -> None:
    progress = st.progress(0, text="Indexing ...")
    indexed = 0
    for i, uf in enumerate(uploaded_files):
        progress.progress(i / len(uploaded_files), text=f"Indexing {uf.name} ...")
        try:
            suffix = Path(uf.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uf.getvalue())
                tmp_path = tmp.name
            vsm.ingest_file(tmp_path)
            os.unlink(tmp_path)
            dest = Path(os.getenv("DOCUMENTS_DIR", "./documents")) / uf.name
            dest.write_bytes(uf.getvalue())
            indexed += 1
        except Exception as exc:
            st.error(f"Failed: {uf.name}: {exc}")
    progress.progress(1.0, text="Done!")
    if indexed:
        st.success(f"✅ Indexed {indexed} file(s)!")
        st.session_state.crew = None
    st.rerun()


def _render_main(vsm: VectorStoreManager) -> None:
    st.markdown("""
    <div class="agent-header">
        <h1>🎓 AgentScholar</h1>
        <p>Multi-Agent AI Research Assistant &nbsp;·&nbsp; Detailed Answers &nbsp;·&nbsp;
        Free &amp; Open Source &nbsp;·&nbsp; Groq + Gemini</p>
    </div>
    """, unsafe_allow_html=True)

    remaining = get_remaining_questions()
    if remaining == 0:
        st.error(f"Daily limit of {DAILY_LIMIT} questions reached. Resets tomorrow.")
        return

    st.markdown("### 💬 Ask a Research Question")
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
            st.caption(f"💡 {remaining} questions remaining · Detailed answers · PDF export available")
        with col2:
            submitted = st.form_submit_button("🚀 Research", use_container_width=True, type="primary")

    if submitted and question.strip():
        stats = vsm.get_index_stats()
        if stats.get("total_vectors", 0) == 0:
            st.warning("⚠️ Knowledge base is empty. Upload documents first.")
        else:
            _run_research(question.strip())
    elif submitted:
        st.warning("Please enter a question.")

    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown(f"### 📖 Research History ({len(st.session_state.chat_history)} questions)")
        for i, (q, a, provider) in enumerate(reversed(st.session_state.chat_history)):
            badge_cls = "badge-gemini" if "gemini" in provider.lower() else "badge-groq"
            with st.expander(f"Q: {q[:80]}{'...' if len(q) > 80 else ''}", expanded=(i == 0)):
                st.markdown(
                    f'<span class="provider-badge {badge_cls}">via {provider}</span>',
                    unsafe_allow_html=True
                )
                st.markdown(a)
                # Download buttons
                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "💾 Download TXT",
                        data=f"Q: {q}\n\nA:\n{a}",
                        file_name=f"answer_{i+1}.txt",
                        key=f"dl_txt_{i}",
                    )
                with dl_col2:
                    if st.button("📄 Export PDF", key=f"pdf_btn_{i}"):
                        _export_pdf(q, a, key_suffix=str(i))


def _export_pdf(question: str, answer: str, key_suffix: str = "") -> None:
    """Generate and offer PDF download."""
    try:
        from export import generate_pdf_report
        with st.spinner("Generating PDF report ..."):
            pdf_path = generate_pdf_report(question, answer)
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="⬇️ Download PDF Report",
                data=f.read(),
                file_name=Path(pdf_path).name,
                mime="application/pdf",
                key=f"pdf_dl_{key_suffix}",
            )
        st.success("✅ PDF ready!")
    except ImportError:
        st.error("Run `pip install fpdf2` to enable PDF export.")
    except Exception as exc:
        st.error(f"PDF generation failed: {exc}")


def _run_research(question: str) -> None:
    from agents import get_active_provider
    crew = _get_crew()

    status = st.empty()
    status.info("🔍 Researcher → 🧠 Analyzer → ✅ Fact Checker ... (30–90 seconds)")

    with st.spinner("Agents collaborating — detailed answer incoming ..."):
        try:
            answer = crew.run(question)
            provider = get_active_provider()
        except Exception as exc:
            status.empty()
            st.error(f"❌ Error: {exc}\n\nWait 1 minute and retry, or add GEMINI_API_KEY to .env")
            return

    status.empty()
    provider_display = "Gemini" if "gemini" in answer.lower() else "Groq"

    st.markdown("### ✅ Research Complete")
    badge_cls = "badge-gemini" if provider_display == "Gemini" else "badge-groq"
    st.markdown(
        f'<span class="provider-badge {badge_cls}">Answer generated via {provider_display}</span>',
        unsafe_allow_html=True
    )
    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)

    # Download options
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="💾 Download TXT",
            data=f"Question: {question}\n\nAnswer:\n{answer}",
            file_name="agentscholar_answer.txt",
            mime="text/plain",
        )
    with dl_col2:
        if st.button("📄 Export as PDF"):
            _export_pdf(question, answer, key_suffix="main")

    # Save to session state AND disk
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