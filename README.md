# Healthcare NLP & Machine Learning — MSc Research Portfolio

An academic research prototype originating from a 2022 MSc Data Science dissertation at the University of the West of England, with a 2026 reproducibility demonstration.

## Project 03 — Healthcare Chat AI (2026)

[Explore the new synthetic administrative FAQ assistant](healthcare_ai/README.md) · [Google Colab practice notebook](https://colab.research.google.com/github/thodoan0208/healthcare-nlp-ml-research/blob/main/healthcare_ai/notebooks/03_Healthcare_Chat_AI_Practice.ipynb) · [Vietnamese learning guide](healthcare_ai/LEARNING_GUIDE_VI.md).

Offline TF-IDF/cosine retrieval, an exact-source response, scope/privacy safeguards and a Streamlit UI source. The tiny development set yielded 25/26 correct source-or-refusal decisions after tuning, not independent clinical validation. Generative LLM integration, deployment and independent evaluation are future work. Never enter personal information or use this project for clinical decisions.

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
The synthetic dataset is tiny and intentionally simple. Scores do not establish real-world generalization. Recover and verify original data provenance and licensing; audit duplicate samples and leakage; evaluate on independent data; document model limitations and data governance. Cloud deployment, dense embeddings and generative LLM integration are future work, not completed features.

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
- **Future development:** Generative AI, RAG, cloud deployment and multimodal data processing.

> Academic research prototype. Not intended for clinical use.
