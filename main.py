"""
main.py — Resume Matching Engine (Entry Point)
================================================
Orchestrates the full resume-to-JD matching pipeline:

  1. Load datasets (resumes, JDs, aliases)
  2. Normalize skills for all resumes and JDs
  3. Build shared vocabulary from resume skills
  4. Compute TF-IDF vectors for resumes
  5. Build binary vectors for JDs
  6. Compute cosine similarity matrix
  7. Rank & display Top 3 candidates per JD

Run:
    python main.py

Set DEBUG = True to see all intermediate outputs.

Author:  Hackathon Team
Python:  3.10+ (standard libraries only)
"""

import sys
import time
from typing import List, Dict, Tuple

# ── Force UTF-8 output on Windows ──
# Windows console defaults to cp1252 which can't handle Unicode
# box-drawing characters. This fixes that.
sys.stdout.reconfigure(encoding="utf-8")

# ── Internal modules ──
from data import RESUMES, JOB_DESCRIPTIONS, SKILL_ALIASES
from normalizer import normalize_all_resumes, normalize_all_jds
from tfidf import (
    build_vocabulary,
    compute_document_frequencies,
    compute_idf,
    compute_all_tfidf_vectors,
    build_all_jd_vectors,
)
from similarity import compute_similarity_matrix
from ranking import format_output
from utils import (
    print_section,
    debug_normalized_skills,
    debug_vocabulary,
    debug_document_frequencies,
    debug_idf,
    debug_tfidf_vectors,
    debug_jd_vectors,
    debug_similarity_matrix,
    print_summary_stats,
)


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

DEBUG: bool = False   # Set to True to see all intermediate outputs
TOP_N: int = 3        # Number of top candidates per JD


def main() -> None:
    """
    Main pipeline: ties together all modules in sequence.
    When DEBUG is False, prints ONLY the final Top-3 ranking.
    When DEBUG is True, prints every intermediate step.
    """
    start_time = time.time()

    # ─── Banner (debug only) ──────────────────────────────────
    if DEBUG:
        print("╔════════════════════════════════════════════════════════╗")
        print("║         RESUME MATCHING ENGINE  v1.0                  ║")
        print("║         Korean Tech Hackathon 2026                    ║")
        print("╚════════════════════════════════════════════════════════╝")

    # ===========================================================
    # STEP 1: SKILL NORMALIZATION
    # ===========================================================
    # Convert raw comma-separated skill strings into canonical,
    # deduplicated lists using the SKILL_ALIASES mapping.

    normalized_resumes: List[Dict[str, object]] = normalize_all_resumes(
        RESUMES, SKILL_ALIASES
    )
    normalized_jds: List[Dict[str, object]] = normalize_all_jds(
        JOB_DESCRIPTIONS, SKILL_ALIASES
    )

    if DEBUG:
        print_section("STEP 1: Skill Normalization")
        print(f"  ✓ Normalized {len(normalized_resumes)} resumes")
        print(f"  ✓ Normalized {len(normalized_jds)} job descriptions")
        debug_normalized_skills(normalized_resumes, normalized_jds)

    # ===========================================================
    # STEP 2: VOCABULARY CONSTRUCTION
    # ===========================================================
    # Build a shared vocabulary ONLY from normalized resume skills.
    # Sort alphabetically → deterministic vector ordering.

    vocabulary: List[str] = build_vocabulary(normalized_resumes)

    if DEBUG:
        print_section("STEP 2: Vocabulary Construction")
        print(f"  ✓ Vocabulary built: {len(vocabulary)} unique skills")
        debug_vocabulary(vocabulary)

    # ===========================================================
    # STEP 3: DOCUMENT FREQUENCY & IDF
    # ===========================================================
    # df(skill) = number of resumes containing that skill
    # IDF(skill) = ln(10 / df)  — natural log, no smoothing

    total_resumes: int = len(RESUMES)  # 10
    df: Dict[str, int] = compute_document_frequencies(
        normalized_resumes, vocabulary
    )
    idf: Dict[str, float] = compute_idf(df, total_resumes)

    if DEBUG:
        print_section("STEP 3: Document Frequency & IDF Computation")
        print(f"  ✓ Computed df for {len(df)} skills")
        print(f"  ✓ Computed IDF using {total_resumes} resumes (no smoothing)")
        debug_document_frequencies(df)
        debug_idf(idf)

    # ===========================================================
    # STEP 4: TF-IDF VECTORS (RESUMES)
    # ===========================================================
    # For each resume, compute a dense TF-IDF vector aligned with
    # the vocabulary.
    #   TF = 1/N  (after deduplication, each skill appears once)
    #   TF-IDF = TF × IDF

    resume_vectors: List[Tuple[str, List[float]]] = (
        compute_all_tfidf_vectors(normalized_resumes, vocabulary, idf)
    )

    if DEBUG:
        print_section("STEP 4: TF-IDF Vector Computation (Resumes)")
        print(f"  ✓ Generated {len(resume_vectors)} TF-IDF vectors")
        print(f"  ✓ Vector dimension: {len(vocabulary)}")
        debug_tfidf_vectors(resume_vectors, vocabulary)

    # ===========================================================
    # STEP 5: BINARY VECTORS (JOB DESCRIPTIONS)
    # ===========================================================
    # JD vector: 1.0 if skill in JD, 0.0 otherwise.
    # Uses same vocabulary ordering as resume vectors.

    jd_vectors: List[Tuple[str, str, str, List[float]]] = (
        build_all_jd_vectors(normalized_jds, vocabulary)
    )

    if DEBUG:
        print_section("STEP 5: Binary Vector Construction (JDs)")
        print(f"  ✓ Generated {len(jd_vectors)} JD binary vectors")
        debug_jd_vectors(jd_vectors, vocabulary)

    # ===========================================================
    # STEP 6: COSINE SIMILARITY MATRIX
    # ===========================================================
    # Compute cosine(resume_tfidf, jd_binary) for every pair.
    # Formula: cos(A,B) = (A·B) / (|A|×|B|)

    sim_matrix: List[List[tuple]] = compute_similarity_matrix(
        resume_vectors, jd_vectors
    )

    if DEBUG:
        print_section("STEP 6: Cosine Similarity Computation")
        print(f"  ✓ Computed {len(resume_vectors)}×{len(jd_vectors)} "
              f"similarity matrix")
        debug_similarity_matrix(jd_vectors, sim_matrix)

    # ===========================================================
    # STEP 7: RANKING & FINAL OUTPUT
    # ===========================================================
    # Rank candidates per JD (descending score, alphabetical tie-break).
    # Display Top 3 per JD with scores rounded to 2 decimal places.

    output: str = format_output(jd_vectors, sim_matrix, TOP_N)
    print(output)

    # ===========================================================
    # SUMMARY (debug only)
    # ===========================================================
    if DEBUG:
        print_summary_stats(vocabulary, normalized_resumes)
        elapsed = time.time() - start_time
        print(f"  ⏱  Total execution time: {elapsed:.3f}s")
        print()


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()
