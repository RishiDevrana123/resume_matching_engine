"""
similarity.py — Cosine Similarity Module (Manual Implementation)
=================================================================
Computes cosine similarity between two dense vectors WITHOUT using
any external libraries (no numpy, no sklearn).

Formula:
    Cosine(A, B) = (A · B) / (|A| × |B|)

Where:
    A · B   = Σ (A_i × B_i)           — dot product
    |A|     = √( Σ A_i² )             — Euclidean (L2) norm
    |B|     = √( Σ B_i² )             — Euclidean (L2) norm

Edge Case:
    If either vector is a zero-vector (norm = 0), cosine similarity
    is defined as 0.0 to avoid division by zero.
"""

import math
from typing import List


def dot_product(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute the dot product of two vectors manually.

    Dot(A, B) = Σ (A_i × B_i)  for i = 0..n-1

    Args:
        vec_a: First vector.
        vec_b: Second vector (must be same length as vec_a).

    Returns:
        Scalar dot product value.
    """
    # Validate matching dimensions
    assert len(vec_a) == len(vec_b), (
        f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}"
    )

    total: float = 0.0
    for i in range(len(vec_a)):
        total += vec_a[i] * vec_b[i]
    return total


def euclidean_norm(vec: List[float]) -> float:
    """
    Compute the Euclidean (L2) norm of a vector manually.

    |V| = √( Σ V_i² )

    Args:
        vec: Input vector.

    Returns:
        Non-negative scalar norm.
    """
    sum_of_squares: float = 0.0
    for val in vec:
        sum_of_squares += val * val
    return math.sqrt(sum_of_squares)


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Compute cosine similarity between two vectors.

    Cosine(A, B) = (A · B) / (|A| × |B|)

    Handles the zero-vector edge case: if either norm is 0,
    returns 0.0 (the vectors share no direction).

    Args:
        vec_a: First vector (e.g. resume TF-IDF vector).
        vec_b: Second vector (e.g. JD binary vector).

    Returns:
        Cosine similarity score in range [0.0, 1.0] for
        non-negative vectors (which TF-IDF vectors always are).
    """
    # Compute components
    dot: float = dot_product(vec_a, vec_b)
    norm_a: float = euclidean_norm(vec_a)
    norm_b: float = euclidean_norm(vec_b)

    # Edge case: zero-vector → similarity is 0.0
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Cosine similarity formula
    similarity: float = dot / (norm_a * norm_b)
    return similarity


def compute_similarity_matrix(
    resume_vectors: List[tuple],
    jd_vectors: List[tuple]
) -> List[List[tuple]]:
    """
    Compute cosine similarity of every resume against every JD.

    Args:
        resume_vectors: List of (name, tfidf_vector) tuples.
        jd_vectors:     List of (jd_id, company, role, binary_vector) tuples.

    Returns:
        A 2D list: matrix[j][r] = (resume_name, score)
        where j = JD index and r = resume index.
        Each row corresponds to one JD and contains similarity
        scores for all resumes.
    """
    matrix: List[List[tuple]] = []

    for jd_id, company, role, jd_vec in jd_vectors:
        row: List[tuple] = []
        for name, resume_vec in resume_vectors:
            score: float = cosine_similarity(resume_vec, jd_vec)
            row.append((name, score))
        matrix.append(row)

    return matrix
