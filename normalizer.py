"""
normalizer.py — Skill Normalization Module
============================================
Converts raw comma-separated skill strings into a list of
canonical, deduplicated skill names using the SKILL_ALIASES map.

Normalization Pipeline (per the hackathon spec):
  1. Split the raw string on commas.
  2. Strip whitespace and convert each token to lowercase.
  3. Match MULTI-WORD aliases FIRST (e.g. "machine learning")
     before falling back to single-token lookup.
  4. Map each matched token to its canonical name via SKILL_ALIASES.
  5. Discard any token that is NOT a key in SKILL_ALIASES.
  6. Deduplicate while preserving first-occurrence order.

Deterministic ordering is guaranteed because we iterate left-to-right
and keep only the first occurrence of each canonical skill.
"""

from typing import List, Dict


def _get_multi_word_aliases(aliases: Dict[str, str]) -> List[str]:
    """
    Extract all multi-word alias keys (keys that contain a space),
    sorted longest-first so that greedy matching works correctly.

    Example:
        "natural language processing" is matched before "natural".

    Args:
        aliases: The SKILL_ALIASES dictionary.

    Returns:
        A list of multi-word alias keys sorted by descending length.
    """
    multi_word = [key for key in aliases if " " in key]
    # Sort by length descending → longest phrase matched first
    multi_word.sort(key=lambda k: len(k), reverse=True)
    return multi_word


def normalize_skills(raw_skills: str, aliases: Dict[str, str]) -> List[str]:
    """
    Normalize a raw comma-separated skill string into canonical skills.

    Algorithm:
        1. Split on commas → ["Python", " Machine Learning", ...]
        2. Strip + lowercase each chunk.
        3. For each chunk, try multi-word alias matching first.
        4. If no multi-word match, try single-token lookup.
        5. Discard unknowns.
        6. Deduplicate (keep first occurrence).

    Args:
        raw_skills: Comma-separated skill string (e.g. "Python, ML, SQL").
        aliases:    The SKILL_ALIASES dictionary mapping variant → canonical.

    Returns:
        Ordered list of unique canonical skill names.
    """
    # Pre-compute sorted multi-word aliases for greedy matching
    multi_word_aliases: List[str] = _get_multi_word_aliases(aliases)

    # Step 1 & 2: Split on commas, strip whitespace, lowercase
    raw_tokens: List[str] = [
        token.strip().lower()
        for token in raw_skills.split(",")
        if token.strip()  # skip empty tokens from trailing commas
    ]

    # Step 3–6: Resolve each token to a canonical skill
    seen: set = set()          # tracks canonical skills already added
    canonical_skills: List[str] = []  # preserves insertion order

    for token in raw_tokens:
        resolved: str | None = None  # will hold the canonical name

        # --- Multi-word matching (greedy, longest first) ---
        # Check if the token itself IS a multi-word alias key.
        # This handles cases like "machine learning" arriving as
        # a single comma-separated chunk.
        if token in aliases:
            resolved = aliases[token]
        else:
            # If the token doesn't directly match, check if any
            # multi-word alias is a substring of it (unlikely after
            # comma split, but included for robustness).
            for mw_alias in multi_word_aliases:
                if mw_alias in token:
                    resolved = aliases[mw_alias]
                    break

        # --- Single-token fallback ---
        if resolved is None:
            # The token didn't match any multi-word alias.
            # Try looking it up directly as a single-word alias.
            if token in aliases:
                resolved = aliases[token]

        # --- Discard unknowns ---
        if resolved is None:
            # Token is NOT recognized → skip it silently
            continue

        # --- Deduplication (preserve first-occurrence order) ---
        if resolved not in seen:
            seen.add(resolved)
            canonical_skills.append(resolved)

    return canonical_skills


def normalize_all_resumes(
    resumes: List[Dict[str, str]],
    aliases: Dict[str, str]
) -> List[Dict[str, object]]:
    """
    Normalize skills for every resume in the dataset.

    Args:
        resumes: List of resume dicts with "name" and "skills" keys.
        aliases: SKILL_ALIASES dictionary.

    Returns:
        List of dicts: [{"name": str, "skills": List[str]}, ...]
        where "skills" is the normalized, deduplicated list.
    """
    normalized: List[Dict[str, object]] = []
    for resume in resumes:
        norm_skills = normalize_skills(resume["skills"], aliases)
        normalized.append({
            "name": resume["name"],
            "skills": norm_skills,
        })
    return normalized


def normalize_all_jds(
    jds: List[Dict[str, str]],
    aliases: Dict[str, str]
) -> List[Dict[str, object]]:
    """
    Normalize skills for every job description.

    JDs have two skill fields: "required_skills" and "preferred_skills".
    Both are combined into a single normalized, deduplicated skill list.

    Args:
        jds:     List of JD dicts with "id", "company", "role",
                 "required_skills", and "preferred_skills".
        aliases: SKILL_ALIASES dictionary.

    Returns:
        List of dicts preserving id/company/role with normalized "skills".
    """
    normalized: List[Dict[str, object]] = []
    for jd in jds:
        # Combine required + preferred skills into one string
        combined_skills = jd["required_skills"]
        if jd.get("preferred_skills"):
            combined_skills += ", " + jd["preferred_skills"]

        norm_skills = normalize_skills(combined_skills, aliases)
        normalized.append({
            "id": jd["id"],
            "company": jd["company"],
            "role": jd["role"],
            "skills": norm_skills,
        })
    return normalized
