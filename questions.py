"""
Generate screening questions and recruiter summary.
Template-based by default; optionally uses OpenAI if API key is in st.secrets.
"""
import os
import random
from typing import List, Dict, Optional


# Template-based question generators
QUESTION_TEMPLATES = {
    "missing_skill": [
        "The role requires {skill}. Can you walk me through your experience with {skill}, or similar technologies you've used?",
        "We're looking for someone with {skill} experience. Have you worked with {skill} in production, or is there a comparable tool you've used?",
        "{skill} is a key requirement for this position. What's your familiarity level with {skill}?",
    ],
    "partial_match": [
        "You mention {skill} on your resume. Can you describe a project where you used {skill} at scale?",
        "Your resume lists {skill}. What's the most complex challenge you've solved using {skill}?",
    ],
    "experience_depth": [
        "This role involves significant work with {skill}. How many years of hands-on experience do you have with {skill}?",
        "We need deep expertise in {skill}. Can you share an example of a production system you've built or maintained using {skill}?",
    ],
    "soft_skill": [
        "This position requires strong collaboration across teams. Can you describe a time you had to align stakeholders with competing priorities?",
        "We value mentoring and knowledge sharing. Tell me about a time you helped a junior team member grow technically.",
    ]
}

SUMMARY_TEMPLATES = [
    "Strong match: {matched_count}/{jd_count} required skills present. Key strengths: {top_skills}. Main gaps: {gaps}. Recommend {action}.",
    "Candidate has {matched_count} of {jd_count} required skills ({pct}%). Core competencies in {top_skills}. Missing: {gaps}. Suggest {action}.",
    "Good alignment on {top_skills}. {missing_count} gaps in {gaps}. Overall {pct}% match. {action}.",
]


def generate_questions_local(
    matched_skills: List[str],
    missing_skills: List[str],
    extra_skills: List[str],
    jd_text: str,
    max_questions: int = 3
) -> List[str]:
    """
    Generate 3 screening questions from gaps and matches using templates.
    Prioritizes missing skills, then deep-dives on matched skills.
    """
    questions = []

    # 1. Questions for top missing skills (most important)
    for skill in missing_skills[:max_questions]:
        template = random.choice(QUESTION_TEMPLATES["missing_skill"])
        questions.append(template.format(skill=skill))
        if len(questions) >= max_questions:
            break

    # 2. If we need more, probe on matched skills (verify depth)
    if len(questions) < max_questions and matched_skills:
        for skill in matched_skills[:max_questions - len(questions)]:
            template = random.choice(QUESTION_TEMPLATES["partial_match"])
            questions.append(template.format(skill=skill))
            if len(questions) >= max_questions:
                break

    # 3. If still need more, add a soft skill question
    if len(questions) < max_questions:
        template = random.choice(QUESTION_TEMPLATES["soft_skill"])
        questions.append(template)

    return questions[:max_questions]


def generate_summary_local(
    matched_skills: List[str],
    missing_skills: List[str],
    score: float,
    jd_skills_count: int
) -> str:
    """Generate a crisp 5-line recruiter summary using templates."""
    matched_count = len(matched_skills)
    missing_count = len(missing_skills)
    pct = round(score)

    top_skills = ", ".join(matched_skills[:3]) if matched_skills else "none"
    gaps = ", ".join(missing_skills[:3]) if missing_skills else "none"

    if score >= 75:
        action = "proceed to phone screen"
    elif score >= 50:
        action = "schedule a technical screen to verify gaps"
    else:
        action = "consider other candidates or request a skills assessment"

    template = random.choice(SUMMARY_TEMPLATES)
    summary = template.format(
        matched_count=matched_count,
        jd_count=jd_skills_count,
        pct=pct,
        top_skills=top_skills,
        gaps=gaps,
        missing_count=missing_count,
        action=action
    )

    # Ensure it's roughly 5 lines by adding line breaks
    lines = summary.split(". ")
    if len(lines) < 4:
        # Pad with additional context
        lines.append(f"Match score: {score}%")
        lines.append(f"Recommended next step: {action}")

    return "\n".join(lines[:5])


def generate_questions_llm(
    matched_skills: List[str],
    missing_skills: List[str],
    extra_skills: List[str],
    jd_text: str,
    resume_text: str,
    max_questions: int = 3
) -> Optional[List[str]]:
    """
    Generate questions using OpenAI if API key available.
    Returns None if not available or fails (fallback to local).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        # Try streamlit secrets
        try:
            import streamlit as st
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            pass

    if not api_key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        prompt = f"""You are a technical recruiter. Generate exactly {max_questions} screening questions for a candidate.

Job Description (key parts): {jd_text[:2000]}

Candidate's matched skills: {', '.join(matched_skills) if matched_skills else 'none'}
Candidate's missing skills (gaps): {', '.join(missing_skills) if missing_skills else 'none'}
Additional skills candidate has: {', '.join(extra_skills[:5]) if extra_skills else 'none'}

Generate {max_questions} specific, tailored screening questions that:
1. Probe the most critical missing skills
2. Verify depth on claimed matched skills
3. Are open-ended and behavioral/technical

Return ONLY a JSON array of strings, e.g. ["Question 1", "Question 2", "Question 3"]"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=500
        )

        import json
        content = response.choices[0].message.content.strip()
        # Parse JSON array
        questions = json.loads(content)
        if isinstance(questions, list) and all(isinstance(q, str) for q in questions):
            return questions[:max_questions]

    except Exception:
        pass

    return None


def generate_summary_llm(
    matched_skills: List[str],
    missing_skills: List[str],
    score: float,
    jd_skills_count: int,
    jd_text: str,
    resume_text: str
) -> Optional[str]:
    """
    Generate summary using OpenAI if API key available.
    Returns None if not available or fails (fallback to local).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            pass

    if not api_key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        prompt = f"""You are a technical recruiter. Write a crisp 5-line summary for a hiring manager.

Match score: {score}%
JD skills required: {jd_skills_count}
Matched skills: {', '.join(matched_skills) if matched_skills else 'none'}
Missing skills: {', '.join(missing_skills) if missing_skills else 'none'}

Write exactly 5 lines covering:
1. Overall match assessment (strong/partial/weak)
2. Top 2-3 strengths
3. Top 2-3 gaps
4. Risk/concern if any
5. Clear recommendation (proceed to screen / assess gaps / pass)

Each line should be one sentence. No bullet points, no markdown."""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=300
        )

        summary = response.choices[0].message.content.strip()
        lines = [l.strip() for l in summary.split('\n') if l.strip()]
        if len(lines) >= 4:
            return "\n".join(lines[:5])

    except Exception:
        pass

    return None


def generate_questions(
    matched_skills: List[str],
    missing_skills: List[str],
    extra_skills: List[str],
    jd_text: str,
    resume_text: str,
    max_questions: int = 3
) -> List[str]:
    """Main entry: try LLM first, fallback to local templates."""
    llm_questions = generate_questions_llm(
        matched_skills, missing_skills, extra_skills, jd_text, resume_text, max_questions
    )
    if llm_questions:
        return llm_questions
    return generate_questions_local(matched_skills, missing_skills, extra_skills, jd_text, max_questions)


def generate_summary(
    matched_skills: List[str],
    missing_skills: List[str],
    score: float,
    jd_skills_count: int,
    jd_text: str,
    resume_text: str
) -> str:
    """Main entry: try LLM first, fallback to local templates."""
    llm_summary = generate_summary_llm(
        matched_skills, missing_skills, score, jd_skills_count, jd_text, resume_text
    )
    if llm_summary:
        return llm_summary
    return generate_summary_local(matched_skills, missing_skills, score, jd_skills_count)