"""
ranking.py — Ranking & Output Formatting Module
=================================================
Takes the similarity matrix and produces the final ranked output:
  • Ranks resumes by descending cosine similarity for each JD.
  • Breaks ties alphabetically by candidate name.
  • Returns the Top 3 candidates per JD.
  • Rounds scores to 2 decimal places.
"""

from typing import List, Tuple


def rank_candidates(
    scores: List[Tuple[str, float]],
    top_n: int = 3
) -> List[Tuple[str, float]]:
    """
    Rank candidates by similarity score (descending).
    Break ties alphabetically by name (ascending).

    Tie-breaking logic:
        If two candidates have the same rounded score,
        the one whose name comes first alphabetically wins.

    Args:
        scores: List of (name, raw_score) tuples.
        top_n:  Number of top candidates to return (default: 3).

    Returns:
        Top-N list of (name, rounded_score) tuples, sorted by
        descending score then ascending name.
    """
    # Round scores to 2 decimal places for final output
    rounded: List[Tuple[str, float]] = [
        (name, round(score, 2)) for name, score in scores
    ]

    # Sort by: 1) score DESCENDING (-score), 2) name ASCENDING (name)
    # Python's sort is stable, and using a tuple key handles both criteria
    ranked: List[Tuple[str, float]] = sorted(
        rounded,
        key=lambda x: (-x[1], x[0])  # negative score for descending
    )

    # Return only top N
    return ranked[:top_n]


def format_output(
    jd_vectors: List[tuple],
    similarity_matrix: List[List[tuple]],
    top_n: int = 3
) -> str:
    """
    Format the final output string exactly as required by the hackathon.

    Output format per JD:
        JD-1 — Kakao (ML Engineer)
        Name(score), Name(score), Name(score)

    Args:
        jd_vectors:        List of (jd_id, company, role, vector) tuples.
        similarity_matrix: matrix[j] = list of (name, score) for JD j.
        top_n:             Number of top candidates per JD.

    Returns:
        Formatted multi-line string ready for console output.
    """
    output_lines: List[str] = []

    for jd_idx, (jd_id, company, role, _) in enumerate(jd_vectors):
        # Get ranked candidates for this JD
        ranked = rank_candidates(similarity_matrix[jd_idx], top_n)

        # Format header: "JD-1 — Kakao (ML Engineer)"
        header: str = f"{jd_id} — {company} ({role})"

        # Format candidate list: "Name(0.85), Name(0.72), Name(0.65)"
        candidates_str: str = ", ".join(
            f"{name}({score:.2f})" for name, score in ranked
        )

        output_lines.append(header)
        output_lines.append(candidates_str)
        output_lines.append("")  # blank line between JDs

    return "\n".join(output_lines)
