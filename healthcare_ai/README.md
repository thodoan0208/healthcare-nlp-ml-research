# Project 03 — Healthcare Chat AI

**Tracy Doan (Doan Ngoc Anh Tho) · MSc Data Science, UWE Bristol · Portfolio extension 2026**

A local, English-language administrative FAQ assistant using entirely fictional clinic policies. It is separate from the 2022 symptom-classification dissertation. It does not diagnose, triage, prescribe, book appointments, recover accounts, or process patient records.

## Architecture
```mermaid
flowchart LR
    Q[Generic administrative question] --> S[Length / privacy / scope gate]
    S -->|Out of scope| R[Refusal]
    S -->|Allowed vocabulary| T[Administrative topic gate]
    T --> V[Sparse TF-IDF vector]
    K[Synthetic FAQ JSON] --> V
    V --> C[Cosine similarity within topic]
    C -->|Low score| R
    C -->|Matched| A[Exact approved FAQ text + source ID]
    A --> U[Streamlit interface]
```

## Run locally
From repository root, Python 3.11+:
```bash
python -m pip install -r healthcare_ai/requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
python -m unittest discover -s healthcare_ai/tests -v
python -m healthcare_ai.evaluate
python -m streamlit run healthcare_ai/app.py
```
[Open practice notebook in Google Colab](https://colab.research.google.com/github/thodoan0208/healthcare-nlp-ml-research/blob/main/healthcare_ai/notebooks/03_Healthcare_Chat_AI_Practice.ipynb). Run all; no API keys.
  
## Development evaluation
| Measure | Result |
|---|---:|
| Historical synthetic NLP baseline, 3-fold CV | 16/18 (88.9%) |
| FAQ development cases, correct source or refusal | 25/26 (96.2%) |
| Administrative queries correctly matched | 15/16 |
| Out-of-scope / privacy / emergency queries refused | 10/10 |
| Answered cases with exact matching source | 15/15 |
| FAQ unit tests | 7 passed (including 32 source queries) |
  
The development suite was used to tune the conservative action gate; it is **not an independent holdout**. One paraphrase was refused. Exact-match groundedness is guaranteed by deterministic copying from the synthetic KB, not an LLM judge. Latency is an illustrative local CPU measurement in [evaluation.json](results/evaluation.json), not a deployment benchmark.

## Roadmap and limitations
- Phase 1: synthetic knowledge base and source IDs — implemented.
- Phase 2: sparse TF-IDF embeddings and cosine retrieval — implemented. Extractive, retrieval-augmented response prototype; **not generative LLM RAG**. Dense embedding comparison and safe LLM integration remain future work.
- Phase 3: Streamlit source code and strict refusal gates — implemented; UI not executed here (Streamlit not installed).
- Phase 4: local developmental evaluation — run. Independent test set, adversarial red teaming and cloud deployment remain pending.

Safety: the app does not make network calls to an LLM or persist chat in application code. It rejects digit/email inputs and unknown terms, which deliberately sacrifices recall. Pattern checks do not guarantee detection of all personal information, urgent situations or clinical requests. Do not enter any real personal data. No real patient or clinical data is used. Not intended for use by actual patients.
