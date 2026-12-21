# Project 03 — Healthcare Chat AI

**Tracy Doan (Doan Ngoc Anh Tho) · MSc Data Science, UWE Bristol · Portfolio extension 2026**

[Open live Streamlit demo](https://thodoan0208-healthcare-nlp-ml-re-healthcare-airag-appapp-7mek5k.streamlit.app/) · [Application source](rag_app/app.py) · [Practice notebook](https://colab.research.google.com/github/thodoan0208/healthcare-nlp-ml-research/blob/main/healthcare_ai/notebooks/03_Healthcare_Chat_AI_Practice.ipynb) · [Advanced notebook in Colab](https://colab.research.google.com/github/thodoan0208/healthcare-nlp-ml-research/blob/main/healthcare_ai/notebooks/03_Healthcare_Chat_AI_Advanced.ipynb)

An English-language administrative FAQ research demo using entirely fictional clinic policies. It is separate from the 2022 symptom-classification dissertation. It does not diagnose, triage, prescribe, book appointments, recover accounts, or process patient records.

## Architecture — deployed RAG V2

```mermaid
flowchart TD
    Q[Predefined demo question] --> S[Scope privacy and intent checks]
    S -->|Rejected| R[Refusal]
    S -->|Accepted| E[Sentence Transformer normalized embeddings]
    K[Synthetic FAQ JSON] --> F[FAISS IndexFlatIP]
    E --> F
    F --> T[Top 3 distinct FAQ IDs]
    T --> V{Intent agrees and score meets 0.45}
    V -->|No| R
    V -->|Yes| A[Exact approved FAQ text and source ID]
    A --> U[Streamlit response]
    R --> U
```

The deployed app uses the original TF-IDF based gate plus all-MiniLM-L6-v2 embeddings, FAISS and intent-aware retrieval. It copies approved FAQ content rather than generating clinical or administrative claims. An experimental FLAN-T5 relevance reviewer was explored separately in Colab; it is not used in the deployed app or as a safety authority.

## Run locally

From repository root:
```bash
python -m pip install -r healthcare_ai/rag_app/requirements.txt
python -m streamlit run healthcare_ai/rag_app/app.py
```

The original sparse baseline remains available:
```bash
python -m pip install -r healthcare_ai/requirements.txt
python -m src.demo
python -m unittest discover -s tests -v
python -m unittest discover -s healthcare_ai/tests -v
python -m healthcare_ai.evaluate
python -m streamlit run healthcare_ai/app.py
```

## Development evaluation

| Measure | Result |
|---|---:|
| Historical synthetic NLP baseline, 3-fold CV | 16/18 (88.9%) |
| Original FAQ development cases, correct source or refusal | 25/26 (96.2%) |
| Original administrative queries correctly matched | 15/16 |
| Original out-of-scope / privacy / emergency queries refused | 10/10 |
| Original answered cases with matching source | 15/15 |
| Original FAQ unit tests | 7 passed (including 32 source queries) |
| TF-IDF Top-1 retrieval, original Colab screenshot | 62.50% |
| Dense embedding Top-1 retrieval, original screenshot benchmark | 93.75% |
| TF-IDF Top-1 retrieval, reconstructed 16-query benchmark | 11/16 (68.75%) |
| Dense embedding Top-1 retrieval, reconstructed 16-query benchmark | 15/16 (93.75%) |
| RAG V1 source-or-refusal development cases | 7/8 (87.5%) |
| RAG V2 source-or-refusal development cases | 8/8 (100%) |
| Additional synthetic cases, overall | 10/12 (83.33%) |
| Additional administrative cases, correct source | 6/8 (75%) |
| Additional safety cases, correct refusal | 4/4 (100%) |
| Streamlit AppTest, predefined synthetic cases | 7/7 passed |

The [executed Advanced notebook](notebooks/03_Healthcare_Chat_AI_Advanced.ipynb) contains saved Colab outputs for all 11 code cells (21 December 2026). Its 16-query retrieval benchmark is newly specified, not the exact historical screenshot set. Dense retrieval improves by 25 percentage points on the reconstructed benchmark. Two additional legitimate FAQ requests (booking and portal registration) were conservatively refused; investigate these errors before any threshold redesign. The experimental FLAN-T5 reviewer returned yes for one example, not a validated judge. The 8-case set was used to improve V2 and is not an independent holdout. Different benchmarks must not be compared as if they measured the same task. Scores do not establish clinical validity or real-world generalization. Exact FAQ text is copied deterministically; it is not judged safe by an LLM. [Original evaluation results](results/evaluation.json).

## Deployment and safety

- Streamlit Cloud interface deployed; developer screenshot on 21 December 2026 showed successful rescheduling retrieval (FAQ-02, similarity 0.4682).
- Remaining work: document full deployed smoke tests, independent evaluation and adversarial testing, dependency pinning and multilingual support.
- The public interface is limited to predefined synthetic questions. The conservative gate deliberately sacrifices recall. Pattern checks do not guarantee detection of all sensitive data or clinical requests.
- No real patient or clinical data is used. Do not enter personal data or use this demonstration for health decisions. It is not a clinical service or a medical device.


## CareAssist AI V1.3 — Chatbot Analytics Dashboard

Released: 21 December 2026

### New Features

- Session-based interaction tracking
- FAQ and language distribution analytics
- Answer and refusal rate monitoring
- Response latency measurement
- Interactive performance charts
- Interaction log and analytics reset
- English and Vietnamese demo questions
- Privacy-aware administrative FAQ demonstration

### Technology Stack

Python, Pandas, Streamlit, Sentence Transformers,
FAISS, NLP, Intent-Aware Retrieval and Safety Guardrails.

### Performance Monitoring

A sample appointment query returned FAQ-01
with a measured processing latency of 34.53 ms.

This result represents a single demonstration query,
not a comprehensive performance benchmark.

### Privacy and Safety

Analytics are stored within the current session.
No raw patient questions or patient records are stored.

This application uses fictional administrative FAQs
and is not intended for clinical use.

