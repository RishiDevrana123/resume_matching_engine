"""
utils.py — Utility & Debug Printing Module
============================================
Provides optional debug printing functions for intermediate pipeline
outputs. These help with validation and interview discussion.

All debug functions are gated behind a `debug` flag so they can be
toggled on/off without modifying the main pipeline.
"""

from typing import List, Dict, Tuple
from collections import Counter


# ═══════════════════════════════════════════════════════════════
# SECTION DIVIDER HELPERS
# ═══════════════════════════════════════════════════════════════

def print_section(title: str, char: str = "═", width: int = 60) -> None:
    """Print a visually distinct section header for console output."""
    print(f"\n{char * width}")
    print(f"  {title}")
    print(f"{char * width}")


def print_subsection(title: str) -> None:
    """Print a lighter subsection header."""
    print(f"\n  ── {title} ──")


# ═══════════════════════════════════════════════════════════════
# DEBUG: NORMALIZED SKILLS
# ═══════════════════════════════════════════════════════════════

def debug_normalized_skills(
    normalized_resumes: List[Dict[str, object]],
    normalized_jds: List[Dict[str, object]]
) -> None:
    """
    Print normalized skills for all resumes and JDs.
    Useful for verifying the normalization pipeline.
    """
    print_section("DEBUG: Normalized Skills")

    print_subsection("Resumes")
    for resume in normalized_resumes:
        skills_str = ", ".join(resume["skills"])
        print(f"    {resume['name']:6s} → [{skills_str}]")

    print_subsection("Job Descriptions")
    for jd in normalized_jds:
        skills_str = ", ".join(jd["skills"])
        print(f"    {jd['id']} ({jd['company']}) → [{skills_str}]")


# ═══════════════════════════════════════════════════════════════
# DEBUG: VOCABULARY
# ═══════════════════════════════════════════════════════════════

def debug_vocabulary(vocabulary: List[str]) -> None:
    """Print the shared vocabulary with indices."""
    print_section("DEBUG: Vocabulary")
    print(f"  Size: {len(vocabulary)} skills\n")
    for idx, skill in enumerate(vocabulary):
        print(f"    [{idx:2d}] {skill}")


# ═══════════════════════════════════════════════════════════════
# DEBUG: DOCUMENT FREQUENCIES
# ═══════════════════════════════════════════════════════════════

def debug_document_frequencies(df: Dict[str, int]) -> None:
    """Print document frequency for each skill."""
    print_section("DEBUG: Document Frequencies (df)")
    for skill in sorted(df.keys()):
        print(f"    {skill:25s}  df = {df[skill]}")


# ═══════════════════════════════════════════════════════════════
# DEBUG: IDF VALUES
# ═══════════════════════════════════════════════════════════════

def debug_idf(idf: Dict[str, float]) -> None:
    """Print IDF values for each skill."""
    print_section("DEBUG: IDF Values")
    print(f"  Formula: IDF(skill) = ln(10 / df)\n")
    for skill in sorted(idf.keys()):
        print(f"    {skill:25s}  IDF = {idf[skill]:.4f}")


# ═══════════════════════════════════════════════════════════════
# DEBUG: TF-IDF VECTORS
# ═══════════════════════════════════════════════════════════════

def debug_tfidf_vectors(
    resume_vectors: List[Tuple[str, List[float]]],
    vocabulary: List[str]
) -> None:
    """Print TF-IDF vectors for all resumes in a readable format."""
    print_section("DEBUG: TF-IDF Vectors (Resumes)")
    for name, vector in resume_vectors:
        print(f"\n    {name}:")
        for idx, val in enumerate(vector):
            if val > 0:  # Only print non-zero entries for clarity
                print(f"      {vocabulary[idx]:25s}  = {val:.4f}")


# ═══════════════════════════════════════════════════════════════
# DEBUG: JD BINARY VECTORS
# ═══════════════════════════════════════════════════════════════

def debug_jd_vectors(
    jd_vectors: List[Tuple[str, str, str, List[float]]],
    vocabulary: List[str]
) -> None:
    """Print binary vectors for all JDs."""
    print_section("DEBUG: JD Binary Vectors")
    for jd_id, company, role, vector in jd_vectors:
        print(f"\n    {jd_id} — {company} ({role}):")
        for idx, val in enumerate(vector):
            if val > 0:
                print(f"      {vocabulary[idx]:25s}  = {val:.1f}")


# ═══════════════════════════════════════════════════════════════
# DEBUG: SIMILARITY MATRIX
# ═══════════════════════════════════════════════════════════════

def debug_similarity_matrix(
    jd_vectors: List[Tuple[str, str, str, List[float]]],
    similarity_matrix: List[List[tuple]]
) -> None:
    """Print the full similarity matrix: every resume vs every JD."""
    print_section("DEBUG: Similarity Matrix")
    for jd_idx, (jd_id, company, role, _) in enumerate(jd_vectors):
        print(f"\n    {jd_id} — {company} ({role}):")
        # Sort by score descending for readability
        sorted_scores = sorted(
            similarity_matrix[jd_idx],
            key=lambda x: (-x[1], x[0])
        )
        for name, score in sorted_scores:
            bar = "█" * int(score * 30)  # visual bar
            print(f"      {name:6s}  {score:.4f}  {bar}")


# ═══════════════════════════════════════════════════════════════
# SUMMARY STATISTICS
# ═══════════════════════════════════════════════════════════════

def print_summary_stats(
    vocabulary: List[str],
    normalized_resumes: List[Dict[str, object]]
) -> None:
    """
    Print final summary section:
      • Vocabulary size
      • Top normalized skills by frequency across all resumes
      • Execution success message
    """
    print_section("SUMMARY STATISTICS", "─")

    # Vocabulary size
    print(f"  Vocabulary size: {len(vocabulary)} unique skills")

    # Count skill frequency across all resumes
    skill_counter: Counter = Counter()
    for resume in normalized_resumes:
        for skill in resume["skills"]:
            skill_counter[skill] += 1

    # Top 10 most common skills
    print(f"\n  Top normalized skills (frequency across 10 resumes):")
    for skill, count in skill_counter.most_common(10):
        bar = "■" * count
        print(f"    {skill:25s}  {count:2d}  {bar}")

    print(f"\n  ✓ Execution completed successfully")
