# Resume Matching Engine 🇰🇷

> A production-quality, interview-ready Python project for the Korean Tech Hackathon 2026.  
> Matches candidate resumes to job descriptions using **TF-IDF** and **Cosine Similarity** — built entirely with Python standard libraries.

---

## 📁 Project Structure

```
resume_matching_engine/
│
├── main.py           # Entry point — orchestrates the full pipeline
├── data.py           # All datasets: resumes, JDs, skill aliases
├── normalizer.py     # Skill normalization (alias mapping, dedup)
├── tfidf.py          # TF-IDF computation (manual, no numpy)
├── similarity.py     # Cosine similarity (manual dot product & norms)
├── ranking.py        # Candidate ranking & output formatting
├── utils.py          # Debug printing & summary statistics
└── README.md         # This file
```

---

## 🚀 How to Run

```bash
cd resume_matching_engine
python main.py
```

**Requirements:** Python 3.10+ (only standard libraries used — no pip install needed).

Toggle `DEBUG = True/False` in `main.py` to show/hide intermediate outputs.

---

## 🔧 Algorithm Pipeline

### 1. Skill Normalization (`normalizer.py`)

Raw skill strings like `"Python, ML, React.js"` are normalized through:

| Step | Action | Example |
|------|--------|---------|
| 1 | Split on commas | `["Python", " ML", " React.js"]` |
| 2 | Strip + lowercase | `["python", "ml", "react.js"]` |
| 3 | Multi-word alias match (longest first) | `"machine learning" → "machine learning"` |
| 4 | Single-token alias lookup | `"ml" → "machine learning"`, `"react.js" → "react"` |
| 5 | Discard unknowns | Tokens not in `SKILL_ALIASES` are dropped |
| 6 | Deduplicate (preserve order) | First occurrence wins |

**Why multi-word first?** To prevent `"machine learning"` from being split into `"machine"` + `"learning"` and both being discarded.

### 2. Vocabulary Construction (`tfidf.py → build_vocabulary`)

- Built **only** from normalized resume skills (not JDs).
- Sorted **alphabetically** for deterministic vector alignment.
- Same ordering used for both resume TF-IDF vectors and JD binary vectors.

### 3. TF-IDF Computation (`tfidf.py`)

#### Term Frequency (TF)
```
TF(skill, resume) = count(skill in resume) / total_unique_skills(resume)
```
After deduplication, every skill appears exactly once:
```
TF = 1 / N    where N = number of unique skills
```

#### Inverse Document Frequency (IDF)
```
IDF(skill) = ln(10 / df(skill))
```
- `ln` = natural logarithm (`math.log`)
- `10` = total resume count (corpus size)
- `df` = number of resumes containing the skill
- **No smoothing** applied

#### TF-IDF Vector
```
TF-IDF(skill, resume) = TF × IDF
```
Dense vector of length `|vocabulary|`, aligned with vocabulary ordering.

### 4. JD Binary Vectors (`tfidf.py → build_jd_binary_vector`)

```
vector[i] = 1.0  if vocabulary[i] is in the JD's skills
vector[i] = 0.0  otherwise
```

### 5. Cosine Similarity (`similarity.py`)

```
Cosine(A, B) = (A · B) / (|A| × |B|)
```

| Component | Formula |
|-----------|---------|
| Dot Product | `Σ (A_i × B_i)` |
| Euclidean Norm | `√(Σ A_i²)` |
| Edge Case | If `|A|` or `|B|` = 0 → similarity = 0.0 |

### 6. Ranking (`ranking.py`)

1. Compute similarity for every (resume, JD) pair.
2. Sort **descending** by score.
3. Break ties **alphabetically** by candidate name.
4. Return **Top 3** per JD.
5. Round scores to **2 decimal places**.

---

## 📋 Expected Output Format

```
JD-1 — Kakao (ML Engineer)
지민(0.85), 하은(0.82), 하린(0.75)

JD-2 — Naver (Backend Engineer)
서연(0.90), 도윤(0.87), 지우(0.65)

JD-3 — Line (Frontend Engineer)
수아(0.88), 민준(0.85), 시우(0.78)
```

*(Exact scores depend on the dataset and normalization.)*

---

## 📊 Algorithm Complexity

| Operation | Time Complexity | Space Complexity |
|-----------|----------------|-----------------|
| Normalization | O(R × S × A) | O(R × S) |
| Vocabulary Build | O(R × S × log(V)) | O(V) |
| Document Frequency | O(R × S) | O(V) |
| IDF Computation | O(V) | O(V) |
| TF-IDF Vectors | O(R × V) | O(R × V) |
| JD Binary Vectors | O(J × V) | O(J × V) |
| Cosine Similarity | O(R × J × V) | O(R × J) |
| Ranking | O(J × R log R) | O(R) |

Where:
- `R` = number of resumes (10)
- `S` = max skills per resume
- `A` = number of aliases
- `V` = vocabulary size
- `J` = number of JDs (3)

**Total:** O(R × J × V) — dominated by similarity computation.  
For our dataset (R=10, J=3, V≈20), this runs in microseconds.

---

## 🧪 Debugging

Set `DEBUG = True` in `main.py` to print:

- ✅ Normalized skills (per resume & JD)
- ✅ Vocabulary (with indices)
- ✅ Document frequencies
- ✅ IDF values
- ✅ TF-IDF vectors (non-zero entries)
- ✅ JD binary vectors
- ✅ Full similarity matrix with visual bars

---

## 🎯 Design Decisions

1. **No external libraries** — Uses only `math`, `collections`, `typing` per hackathon rules.
2. **Modular architecture** — Each module has a single responsibility.
3. **Type hints everywhere** — Makes the code self-documenting and IDE-friendly.
4. **Deterministic results** — Alphabetical vocabulary, stable sort, consistent ordering.
5. **Edge-case handling** — Zero vectors, empty skills, missing aliases all handled gracefully.

---

## 📝 Interview Discussion Points

- **Why TF-IDF over raw counts?** TF-IDF penalizes common skills (e.g., "python") and rewards rare, distinctive ones (e.g., "computer vision").
- **Why binary vectors for JDs?** JDs list *required* skills, not *proficiency* — presence/absence is the right signal.
- **Why cosine over Euclidean?** Cosine measures *direction* (skill overlap), not magnitude (number of skills). A resume with 3 relevant skills out of 3 should rank higher than one with 3 out of 20.
- **Why alphabetical vocabulary?** Ensures deterministic vector alignment across all documents without needing an explicit index map.
