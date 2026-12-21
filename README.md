# Healthcare NLP & Machine Learning — MSc Research Portfolio

An academic research prototype originating from a 2022 MSc Data Science dissertation at the University of the West of England, with a 2026 reproducibility demonstration.

## Project 03 — Healthcare Chat AI (2026)

[Explore the new synthetic administrative FAQ assistant](healthcare_ai/README.md) · [Google Colab practice notebook](https://colab.research.google.com/github/thodoan0208/healthcare-nlp-ml-research/blob/main/healthcare_ai/notebooks/03_Healthcare_Chat_AI_Practice.ipynb) · 

**[Open live Streamlit demo](https://thodoan0208-healthcare-nlp-ml-re-healthcare-airag-appapp-7mek5k.streamlit.app/)** · [Application source](healthcare_ai/rag_app/app.py)

The 2026 extension uses an existing TF-IDF scope and intent gate, Sentence Transformers embeddings, FAISS vector search and exact-source FAQ responses. The deployed research demo offers predefined synthetic administrative questions only. The rescheduling flow (FAQ-02) was observed working in the deployed UI on 21 December 2026. A separate FLAN-T5 relevance reviewer was explored in Colab; it is not part of the deployed app. See the [development evaluation and limitations](healthcare_ai/README.md). Never enter personal information or use this project for clinical decisions.

## Original research (2022)
The dissertation investigated NLP preprocessing, symptom-based classification and conversational interfaces. Original notebooks include Decision Tree and SVM experiments, NLTK bag-of-words utilities and a PyTorch feed-forward network definition. The dissertation also discusses TF-IDF, cosine similarity, KNN and Random Forest. Original training/testing CSVs are not included; historical results have not been independently reproduced. The network definition alone does not establish trained-model performance.

## Reproducibility extension (2026)
A small synthetic, non-clinical text-intent classification example uses TF-IDF and linear SVM in a scikit-learn Pipeline, with stratified three-fold evaluation and smoke tests. It is not a reproduction of disease prediction results and is not a medical device. It does not provide diagnosis or treatment advice.

```mermaid
flowchart LR
 A[Synthetic text and labels] --> B[Stratified folds]
 B --> C[TF-IDF fitted within each training fold]
 C --> D[Linear SVM]
 D --> E[Held-out predictions]
 E --> F[Classification report]
```

## Run
```bash
python -m pip install -r requirements.txt
python -m src.demo
python -m unittest discover -s tests
```

## Repository structure
- `src/demo.py`: synthetic intent classification demonstration
- `tests/`: basic smoke tests
- `demo_results.txt`: local synthetic evaluation output
- Original 2022 notebooks (`*.ipynb` in repository root): preserved unchanged; not verified runnable.
- `healthcare_ai/`: 2026 administrative FAQ assistant, data, tests, evaluation, Streamlit source and notebook.

## Limitations and future work
The synthetic dataset is tiny and intentionally simple. Scores do not establish real-world generalization. Recover and verify original data provenance and licensing; audit duplicate samples and leakage; evaluate on independent data; document model limitations and data governance. Independent evaluation, broader adversarial testing, and deployment monitoring remain future work. The cloud demo has no generative LLM component.

Research only. Do not use for clinical decisions. Review legacy notebooks for third-party code rights and personal information before public release.

## MSc Data Science Dissertation

**Research Title:** Chatbot Using Machine Learning and Natural Language Processing in Healthcare Predictions

**University:** University of the West of England (UWE Bristol), UK

**Degree:** MSc Data Science

**Year:** 2022

### Research Report

[View Full MSc Dissertation Report (PDF)](./ThoDoan-Disertation_Report.pdf)

### Research Areas

- Natural Language Processing (NLP)
- Supervised Machine Learning
- Support Vector Machine (SVM)
- Decision Tree, Random Forest and KNN
- Neural Network Architecture
- Text Preprocessing and Feature Engineering
- Model Evaluation and Cross-Validation
- Conversational AI and Chatbot Development

### Project Evolution

- **2022:** Original MSc dissertation and research prototype.
- **2026:** Reproducible NLP demonstration, modular Python code and automated testing.
- **December 2026:** Dense embeddings, FAISS, intent-aware extractive RAG and a Streamlit Cloud research demonstration.
- **Future development:** Independent evaluation, multilingual support, and controlled exploration of generative AI.

> Academic research prototype. Not intended for clinical use.

## CareAssist AI V1.4 - Knowledge Base Explorer

- Read-only FAQ catalogue with 8 topics
  and 32 original English questions.
- Keyword search and topic filtering.
- Dynamic knowledge base statistics.
- English, Vietnamese and bilingual display.
- Preservation of the original research data.

## CareAssist AI V1.5 - AI Evaluation Dashboard

Released: 21 December 2026

### End-to-End Classification

| Metric | Result |
|---|---:|
| Accuracy | 96.15% |
| Macro Precision | 98.99% |
| Macro Recall | 94.44% |
| Macro F1-Score | 95.77% |
| Administrative Accuracy | 93.75% |
| Expected Refusal Accuracy | 100% |

### Dense Retrieval Evaluation

| Metric | Result |
|---|---:|
| Hit@1 | 93.75% |
| Recall@3 | 100% |
| MRR@3 | 0.9688 |
| Precision@3 | 33.33% |

### Processing Latency

| Metric | Result |
|---|---:|
| Average | 8.62 ms |
| Median | 12.30 ms |
| P95 | 18.05 ms |
| Maximum | 22.87 ms |

### Evaluation Scope and Limitations

Classification results are based on 26 synthetic
test cases. Retrieval results are based on 16
administrative queries.

One valid rescheduling query was conservatively
refused by the TF-IDF gate.

Evaluation results do not establish clinical
validity or production readiness.

No real patient records are used.
