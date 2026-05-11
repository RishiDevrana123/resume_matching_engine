"""
tfidf.py — TF-IDF Computation Module (No External Libraries)
==============================================================
Implements Term Frequency–Inverse Document Frequency manually
using only Python's built-in `math` module.

Formulas (from the hackathon problem sheet):
────────────────────────────────────────────
  TF(skill, resume) = count(skill in resume) / total_unique_skills(resume)

  After deduplication, every skill appears exactly once, so:
      TF = 1 / N   where N = number of unique skills in the resume

  IDF(skill) = ln( 10 / df(skill) )

  Where:
    • ln   = natural logarithm (math.log)
    • 10   = total number of resumes (corpus size)
    • df   = document frequency (number of resumes containing the skill)

  TF-IDF(skill, resume) = TF × IDF

  No smoothing is applied. IDF uses all 10 resumes.

Dense Vectors:
  Each resume is represented as a vector of length |vocabulary|.
  The i-th element is the TF-IDF weight for vocabulary[i] in that resume.
  If a skill is absent, its weight is 0.0.
"""

import math
from typing import List, Dict, Tuple
from collections import Counter


def build_vocabulary(normalized_resumes: List[Dict[str, object]]) -> List[str]:
    """
    Build a shared, alphabetically-sorted vocabulary from ALL
    normalized resume skills. The vocabulary is built ONLY from
    resumes (not JDs) as specified in the problem.

    Args:
        normalized_resumes: List of dicts with "name" and "skills".

    Returns:
        Sorted list of unique canonical skill names.
    """
    # Collect every unique skill across all resumes
    vocab_set: set = set()
    for resume in normalized_resumes:
        for skill in resume["skills"]:
            vocab_set.add(skill)

    # Sort alphabetically for deterministic vector ordering
    vocabulary: List[str] = sorted(vocab_set)
    return vocabulary


def compute_document_frequencies(
    normalized_resumes: List[Dict[str, object]],
    vocabulary: List[str]
) -> Dict[str, int]:
    """
    Compute document frequency (df) for each skill in the vocabulary.
    df(skill) = number of resumes that contain that skill.

    Args:
        normalized_resumes: List of resume dicts with "skills" lists.
        vocabulary:         The shared vocabulary list.

    Returns:
        Dictionary mapping skill → document frequency count.
    """
    df: Dict[str, int] = {skill: 0 for skill in vocabulary}

    for resume in normalized_resumes:
        # Use a set to count each skill only once per resume
        unique_skills = set(resume["skills"])
        for skill in unique_skills:
            if skill in df:
                df[skill] += 1

    return df


def compute_idf(
    df: Dict[str, int],
    total_documents: int
) -> Dict[str, float]:
    """
    Compute Inverse Document Frequency for each skill.

    Formula:  IDF(skill) = ln( total_documents / df(skill) )

    Note: No smoothing. If df = 0 for a skill (shouldn't happen since
    vocabulary is built from resumes), we avoid division by zero by
    assigning IDF = 0.0.

    Args:
        df:               Document frequency dictionary.
        total_documents:  Total number of resumes (10 in our case).

    Returns:
        Dictionary mapping skill → IDF value.
    """
    idf: Dict[str, float] = {}
    for skill, freq in df.items():
        if freq == 0:
            # Safety: skill is in vocabulary but in no resume (edge case)
            idf[skill] = 0.0
        else:
            # Natural logarithm (base e), NO smoothing
            idf[skill] = math.log(total_documents / freq)
    return idf


def compute_tf(skills: List[str]) -> Dict[str, float]:
    """
    Compute Term Frequency for a single document's skill list.

    After deduplication, each skill appears exactly once, so:
        TF(skill) = 1 / N
    where N = total number of unique skills in the document.

    Args:
        skills: Normalized, deduplicated list of skills for one resume.

    Returns:
        Dictionary mapping skill → TF value.
    """
    n: int = len(skills)
    if n == 0:
        return {}

    # Every skill has equal frequency after deduplication
    tf_value: float = 1.0 / n
    tf: Dict[str, float] = {skill: tf_value for skill in skills}
    return tf


def compute_tfidf_vector(
    skills: List[str],
    vocabulary: List[str],
    idf: Dict[str, float]
) -> List[float]:
    """
    Compute a dense TF-IDF vector for one document, aligned with
    the shared vocabulary.

    Steps:
        1. Compute TF for the document.
        2. For each skill in vocabulary (in order):
           - If skill is in document: vector[i] = TF × IDF
           - Else: vector[i] = 0.0

    Args:
        skills:     Normalized skill list for this document.
        vocabulary: The shared vocabulary (defines vector ordering).
        idf:        IDF dictionary for all vocabulary skills.

    Returns:
        Dense vector of floats, length = len(vocabulary).
    """
    tf: Dict[str, float] = compute_tf(skills)
    vector: List[float] = []

    for skill in vocabulary:
        if skill in tf:
            # TF-IDF = TF × IDF
            vector.append(tf[skill] * idf.get(skill, 0.0))
        else:
            vector.append(0.0)

    return vector


def compute_all_tfidf_vectors(
    normalized_resumes: List[Dict[str, object]],
    vocabulary: List[str],
    idf: Dict[str, float]
) -> List[Tuple[str, List[float]]]:
    """
    Compute TF-IDF vectors for ALL resumes.

    Args:
        normalized_resumes: List of resume dicts.
        vocabulary:         Shared vocabulary.
        idf:                IDF dictionary.

    Returns:
        List of (name, tfidf_vector) tuples.
    """
    result: List[Tuple[str, List[float]]] = []
    for resume in normalized_resumes:
        name: str = resume["name"]
        skills: List[str] = resume["skills"]
        vector: List[float] = compute_tfidf_vector(skills, vocabulary, idf)
        result.append((name, vector))
    return result


def build_jd_binary_vector(
    jd_skills: List[str],
    vocabulary: List[str]
) -> List[float]:
    """
    Build a BINARY vector for a job description.
    Uses the same vocabulary ordering as resume vectors.

    Rules:
        vector[i] = 1.0  if vocabulary[i] is in JD skills
        vector[i] = 0.0  otherwise

    Args:
        jd_skills:  Normalized skill list for this JD.
        vocabulary: The shared vocabulary.

    Returns:
        Binary vector of floats (1.0 or 0.0), length = len(vocabulary).
    """
    skill_set: set = set(jd_skills)
    vector: List[float] = []

    for skill in vocabulary:
        if skill in skill_set:
            vector.append(1.0)
        else:
            vector.append(0.0)

    return vector


def build_all_jd_vectors(
    normalized_jds: List[Dict[str, object]],
    vocabulary: List[str]
) -> List[Tuple[str, str, str, List[float]]]:
    """
    Build binary vectors for ALL job descriptions.

    Args:
        normalized_jds: List of normalized JD dicts.
        vocabulary:     Shared vocabulary.

    Returns:
        List of (id, company, role, binary_vector) tuples.
    """
    result: List[Tuple[str, str, str, List[float]]] = []
    for jd in normalized_jds:
        vector = build_jd_binary_vector(jd["skills"], vocabulary)
        result.append((jd["id"], jd["company"], jd["role"], vector))
    return result
