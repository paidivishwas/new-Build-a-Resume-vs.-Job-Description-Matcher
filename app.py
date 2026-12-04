"""
Resume vs JD Matcher — Streamlit App
A tool for recruiters to match resumes against job descriptions.
"""
import streamlit as st
import json
from pathlib import Path

from parsing import parse_resume, ResumeParseError, clean_text, truncate_text
from matching import compute_match_score, extract_skills, get_skill_categories
from questions import generate_questions, generate_summary


# Page config
st.set_page_config(
    page_title="Resume vs JD Matcher",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polish
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .score-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
    }
    .score-value {
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }
    .metric-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        padding: 1rem;
        border-radius: 0.75rem;
    }
    .skill-tag {
        display: inline-block;
        background: #e0e7ff;
        color: #3730a3;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.875rem;
        margin: 0.25rem;
    }
    .skill-tag-missing {
        background: #fef2f2;
        color: #991b1b;
    }
    .skill-tag-extra {
        background: #f0fdf4;
        color: #166534;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
    }
    .copy-btn {
        background: #f3f4f6;
        border: 1px solid #d1d5db;
        color: #374151;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        cursor: pointer;
    }
    .section-divider {
        border-top: 1px solid #e5e7eb;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Load sample data
@st.cache_data
def load_sample_data():
    """Load built-in sample resume and JD for quick demo."""
    base = Path(__file__).parent / "test_data"
    samples = {}
    for f in base.glob("*.txt"):
        with open(f, 'r', encoding='utf-8') as fp:
            samples[f.stem] = fp.read()
    return samples


def render_header():
    st.markdown('<div class="main-header">📄 Resume vs JD Matcher</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a resume, paste a job description, and get an instant match analysis with screening questions.</div>', unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.header("⚙️ Settings")
        st.caption("Adjust scoring weights (must sum to 1.0)")

        skill_weight = st.slider(
            "Skill Overlap Weight",
            min_value=0.0, max_value=1.0, value=0.7, step=0.05,
            help="Weight for exact/fuzzy skill matching (70% default)"
        )
        similarity_weight = 1.0 - skill_weight
        st.slider(
            "Text Similarity Weight",
            min_value=0.0, max_value=1.0, value=similarity_weight, step=0.05,
            disabled=True,
            help="Weight for TF-IDF cosine similarity (auto-adjusts)"
        )

        st.divider()
        st.caption("🔑 API Keys (optional)")
        st.caption("Add OPENAI_API_KEY to `.streamlit/secrets.toml` for AI-generated questions & summary. App works fully without it.")

        st.divider()
        st.header("📚 Skill Categories")
        categories = get_skill_categories()
        for cat, skills in categories.items():
            with st.expander(f"{cat} ({len(skills)})"):
                st.write(", ".join(sorted(skills.keys())))

        st.divider()
        st.caption("Built for recruiter take-home • v1.0")


def render_inputs():
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("📎 Resume Upload")
        uploaded_file = st.file_uploader(
            "Upload resume (PDF or TXT)",
            type=["pdf", "txt"],
            help="Max 10MB. Text-based PDFs work best. Scanned PDFs will show a warning."
        )

        if st.button("🧪 Try Sample Resume + JD", use_container_width=True):
            st.session_state.use_sample = True

    with col2:
        st.subheader("📋 Job Description")
        jd_text = st.text_area(
            "Paste the job description here",
            height=300,
            placeholder="Paste the full job description...",
            help="Include requirements, responsibilities, and desired skills."
        )

    return uploaded_file, jd_text


def render_results(match_result, resume_text, jd_text):
    """Render the full match analysis."""
    score = match_result["score"]
    skill_score = match_result["skill_score"]
    sim_score = match_result["similarity_score"]
    matched = match_result["matched_skills"]
    missing = match_result["missing_skills"]
    extra = match_result["extra_skills"]
    jd_count = match_result["jd_skills_count"]
    resume_count = match_result["resume_skills_count"]

    # Score Card
    st.markdown("---")
    st.markdown(f"""
    <div class="score-card">
        <div class="score-value">{score}%</div>
        <div class="score-label">Overall Match Score</div>
    </div>
    """, unsafe_allow_html=True)

    # Breakdown metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Skill Overlap", f"{skill_score}%", help=f"{match_result['matched_count']}/{jd_count} JD skills found in resume")
    with col2:
        st.metric("Text Similarity", f"{sim_score}%", help="TF-IDF cosine similarity between resume and JD")
    with col3:
        st.metric("JD Skills", jd_count, help="Unique skills detected in job description")
    with col4:
        st.metric("Resume Skills", resume_count, help="Unique skills detected in resume")

    # Scoring Transparency Expander
    with st.expander("🔍 How this score was calculated", expanded=False):
        st.markdown(f"""
        **Formula:** `Match Score = (Skill Weight × Skill Overlap) + (Similarity Weight × Text Similarity) × 100`

        **Components:**
        - **Skill Overlap ({match_result['skill_weight']:.0%}):** {match_result['matched_count']} of {jd_count} JD skills found in resume = {skill_score}%
          - *Method:* Word-boundary exact match + rapidfuzz (token_set_ratio ≥ 85) against curated skill list with aliases
        - **Text Similarity ({match_result['similarity_weight']:.0%}):** TF-IDF cosine similarity (1-2 grams, stop words removed) = {sim_score}%
          - *Fallback:* Jaccard word overlap if scikit-learn unavailable

        **Weights can be adjusted in the sidebar.** Default 70/30 favors explicit skill matching.
        """)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Matched Skills
    st.subheader("✅ Matched Skills")
    if matched:
        tags = "".join([f'<span class="skill-tag">{s}</span>' for s in matched])
        st.markdown(tags, unsafe_allow_html=True)
        st.caption(f"{len(matched)} skills matched")
    else:
        st.warning("No matching skills found. The resume may not align with this role's requirements.")

    # Missing/Gap Skills
    st.subheader("❌ Missing / Gap Skills")
    if missing:
        tags = "".join([f'<span class="skill-tag skill-tag-missing">{s}</span>' for s in missing])
        st.markdown(tags, unsafe_allow_html=True)
        st.caption(f"{len(missing)} required skills not found in resume")
    else:
        st.success("All JD skills found in resume! 🎉")

    # Extra Skills (bonus)
    if extra:
        with st.expander(f"➕ Extra Skills on Resume ({len(extra)})", expanded=False):
            tags = "".join([f'<span class="skill-tag skill-tag-extra">{s}</span>' for s in extra])
            st.markdown(tags, unsafe_allow_html=True)
            st.caption("Skills the candidate has that aren't explicitly required by the JD")

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # Screening Questions
    st.subheader("❓ Tailored Screening Questions")
    questions = generate_questions(
        matched, missing, extra, jd_text, resume_text
    )
    for i, q in enumerate(questions, 1):
        st.markdown(f"**Q{i}.** {q}")

    # Recruiter Summary
    st.subheader("📝 Recruiter-Ready Summary")
    summary = generate_summary(
        matched, missing, score, jd_count, jd_text, resume_text
    )

    # Display summary in a nice box
    st.text_area(
        "Summary (copy or download)",
        value=summary,
        height=180,
        key="summary_text",
        help="Select all and copy, or use the download button below"
    )

    col_dl, col_copy = st.columns([1, 1])
    with col_dl:
        st.download_button(
            "📥 Download Summary",
            data=summary,
            file_name=f"match_summary_{score}pct.txt",
            mime="text/plain",
            use_container_width=True
        )
    with col_copy:
        # JavaScript copy button
        st.markdown(f"""
        <button class="copy-btn" onclick="navigator.clipboard.writeText(`{summary.replace('`', '\\`')}`)">
            📋 Copy to Clipboard
        </button>
        """, unsafe_allow_html=True)


def main():
    render_header()
    render_sidebar()

    # Load sample data
    samples = load_sample_data()

    # Handle sample button
    if st.session_state.get("use_sample"):
        uploaded_file = None
        jd_text = samples.get("sample_jd_1", "")
        resume_text = samples.get("sample_resume_1", "")
        st.session_state.use_sample = False
        st.success("Loaded sample data! Click 'Analyze Match' below.")
    else:
        uploaded_file, jd_text = render_inputs()
        resume_text = None

    # Parse resume if uploaded
    if uploaded_file:
        try:
            file_bytes = uploaded_file.read()
            resume_text, warning, is_scanned = parse_resume(file_bytes, uploaded_file.name)
            resume_text = clean_text(resume_text)
            resume_text, truncated = truncate_text(resume_text)

            if warning:
                st.warning(warning)
            if truncated:
                st.info("Resume text was truncated to 50,000 characters for processing.")
            st.success(f"✅ Parsed: {uploaded_file.name} ({len(resume_text)} chars)")

        except ResumeParseError as e:
            st.error(f"❌ {e}")
            resume_text = None
        except Exception as e:
            st.error(f"❌ Unexpected error parsing resume: {e}")
            resume_text = None

    # Validate JD
    jd_text = clean_text(jd_text) if jd_text else ""
    if jd_text:
        jd_text, jd_truncated = truncate_text(jd_text, max_chars=30000)
        if jd_truncated:
            st.info("Job description was truncated to 30,000 characters for processing.")

    # Analyze button
    can_analyze = resume_text and jd_text and resume_text.strip() and jd_text.strip()

    if st.button("🔍 Analyze Match", type="primary", use_container_width=True, disabled=not can_analyze):
        if not can_analyze:
            if not resume_text:
                st.error("Please upload a resume first.")
            if not jd_text:
                st.error("Please paste a job description.")
        else:
            with st.spinner("Analyzing match..."):
                # Get weights from sidebar (stored in session state via slider)
                skill_weight = 0.7  # default, will be overridden by slider
                # Note: In Streamlit, slider values need to be read from session state
                # For simplicity, using the default here; the slider updates session_state

            # Get actual slider values
            skill_weight = st.session_state.get("skill_weight_slider", 0.7)
            similarity_weight = 1.0 - skill_weight

            match_result = compute_match_score(
                resume_text, jd_text,
                skill_weight=skill_weight,
                similarity_weight=similarity_weight
            )

            render_results(match_result, resume_text, jd_text)

    # Footer
    st.markdown("---")
    st.caption("💡 Tip: For best results, use text-based PDFs. Scanned/image PDFs may not extract text correctly.")


if __name__ == "__main__":
    main()