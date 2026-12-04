"""
Skill extraction and matching logic.
Uses curated skills list + rapidfuzz for fuzzy matching + TF-IDF for text similarity.
"""
import json
import re
from pathlib import Path
from typing import List, Set, Dict, Tuple, Optional
from collections import Counter

try:
    from rapidfuzz import fuzz, process
except ImportError:
    fuzz = None
    process = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None


# Load skills from JSON
_SKILLS_PATH = Path(__file__).parent / "skills.json"
_SKILLS_DATA: Dict = {}
_SKILL_ALIASES: Dict[str, str] = {}  # alias -> canonical skill
_ALL_SKILLS: List[str] = []  # list of canonical skills


def _load_skills():
    """Load and flatten skills from JSON into lookup structures."""
    global _SKILLS_DATA, _SKILL_ALIASES, _ALL_SKILLS
    if _SKILLS_DATA:
        return
    with open(_SKILLS_PATH, 'r', encoding='utf-8') as f:
        _SKILLS_DATA = json.load(f)
    for category, skills in _SKILLS_DATA.items():
        for canonical, aliases in skills.items():
            _ALL_SKILLS.append(canonical)
            for alias in aliases:
                _SKILL_ALIASES[alias.lower()] = canonical


_load_skills()


def extract_skills(text: str, min_score: int = 85) -> Set[str]:
    """
    Extract skills from text using word-boundary exact match + rapidfuzz fallback.
    Returns set of canonical skill names found in text.
    """
    if not text:
        return set()

    text_lower = text.lower()
    found = set()

    # 1. Exact word-boundary match for all aliases
    for alias, canonical in _SKILL_ALIASES.items():
        # Word boundary regex: \balias\b
        pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower):
            found.add(canonical)

    # 2. Fuzzy match for skills not found exactly (using rapidfuzz)
    if fuzz and process:
        # Get skills not yet found
        remaining = [s for s in _ALL_SKILLS if s not in found]
        if remaining:
            # Create a search space of remaining skills
            matches = process.extract(text_lower, remaining, scorer=fuzz.token_set_ratio, limit=20)
            for match, score, _ in matches:
                if score >= min_score:
                    found.add(match)

    return found


def compute_tfidf_similarity(resume_text: str, jd_text: str) -> float:
    """
    Compute TF-IDF cosine similarity between resume and JD.
    Returns score 0.0-1.0.
    """
    if not resume_text.strip() or not jd_text.strip():
        return 0.0

    if TfidfVectorizer is None or cosine_similarity is None:
        # Fallback: simple word overlap (Jaccard-ish)
        resume_words = set(resume_text.lower().split())
        jd_words = set(jd_text.lower().split())
        if not resume_words or not jd_words:
            return 0.0
        intersection = resume_words & jd_words
        union = resume_words | jd_words
        return len(intersection) / len(union)

    try:
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(sim)
    except Exception:
        # Ultimate fallback
        resume_words = set(resume_text.lower().split())
        jd_words = set(jd_text.lower().split())
        if not resume_words or not jd_words:
            return 0.0
        return len(resume_words & jd_words) / len(resume_words | jd_words)


def compute_match_score(
    resume_text: str,
    jd_text: str,
    skill_weight: float = 0.7,
    similarity_weight: float = 0.3
) -> Dict:
    """
    Compute match score with transparent breakdown.
    Returns dict with score (0-100) and all components for UI display.
    """
    # Extract skills from both
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    # Skill overlap
    matched_skills = resume_skills & jd_skills
    missing_skills = jd_skills - resume_skills
    extra_skills = resume_skills - jd_skills  # skills candidate has that JD doesn't need

    # Skill score: proportion of JD skills found in resume
    if jd_skills:
        skill_score = len(matched_skills) / len(jd_skills)
    else:
        skill_score = 0.0

    # Text similarity (TF-IDF cosine)
    similarity = compute_tfidf_similarity(resume_text, jd_text)

    # Weighted total
    total_score = (skill_weight * skill_score + similarity_weight * similarity) * 100

    return {
        "score": round(total_score, 1),
        "skill_score": round(skill_score * 100, 1),
        "similarity_score": round(similarity * 100, 1),
        "skill_weight": skill_weight,
        "similarity_weight": similarity_weight,
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "extra_skills": sorted(extra_skills),
        "jd_skills_count": len(jd_skills),
        "resume_skills_count": len(resume_skills),
        "matched_count": len(matched_skills),
        "missing_count": len(missing_skills),
    }


def get_skill_categories() -> Dict[str, List[str]]:
    """Return skills grouped by category for reference."""
    return _SKILLS_DATA