# MindEase — Mental Wellness Support Chatbot
### Final Year CS Project · NLP + ML + Streamlit

> ⚠️ **This is an academic project and support tool only.**
> It is NOT a licensed mental health service and must NOT replace professional therapy.
> If you are in crisis, contact a helpline immediately.

---

## Project Structure

```
mental_wellness_bot/
│
├── nlp/
│   ├── __init__.py
│   └── preprocessor.py          ← NLP pipeline (clean · tokenise · sentiment · intent)
│
├── ai/
│   ├── __init__.py
│   ├── emotion_classifier.py    ← TF-IDF + Logistic Regression emotion model
│   ├── emotion_model.pkl        ← saved model (created after training)
│   └── response_engine.py       ← context-aware response selection
│
├── ui/
│   ├── __init__.py
│   └── app.py                   ← Streamlit web interface
│
├── data/
│   ├── __init__.py
│   └── download_and_train.py    ← downloads real datasets + trains model
│
├── tests/
│   ├── __init__.py
│   └── test_suite.py            ← unit · integration · safety tests (44 cases)
│
├── docs/
│   ├── SEPM_DOCUMENTATION.md    ← SRS · use cases · class diagram · sprints · testing
│   └── VIVA_GUIDE.md            ← 17 Q&As with full answers
│
├── chatbot.py                   ← main orchestrator (MentalWellnessBot class)
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train on real public datasets  (run ONCE — downloads ISEAR + HuggingFace)
python data/download_and_train.py

# 4. Launch the web UI
streamlit run ui/app.py

# 5. Run the full test suite
python -m pytest tests/test_suite.py -v

# 6. CLI mode (no browser needed)
python chatbot.py
```

---

## Architecture

```
User input
    │
    ▼
NLP Pipeline  (nlp/preprocessor.py)
  clean → tokenise → stopwords → lemmatise → VADER sentiment → intent detection
    │
    ▼
Emotion Classifier  (ai/emotion_classifier.py)
  TF-IDF vectorise → Logistic Regression → emotion + confidence
    │
    ▼
Conversation Context  (ai/response_engine.py)
  history tracking → escalation detection → crisis flag
    │
    ▼
Response Engine  (ai/response_engine.py)
  priority rules → template selection → disclaimer injection
    │
    ▼
Bot response  (displayed in Streamlit UI)
```

---

## Modules at a Glance

| File | Responsibility | Key technique |
|------|---------------|---------------|
| `nlp/preprocessor.py` | Text understanding | VADER, NLTK lemmatisation |
| `ai/emotion_classifier.py` | Emotion prediction | TF-IDF + Logistic Regression |
| `ai/response_engine.py` | Response + context | Priority rules, history window |
| `chatbot.py` | Orchestration | Coordinates all modules |
| `ui/app.py` | Web interface | Streamlit |
| `data/download_and_train.py` | Real dataset training | ISEAR + HuggingFace |
| `tests/test_suite.py` | Testing | pytest, parameterised safety tests |

---

## Training Data

| Dataset | Citation | Samples | Emotions |
|---------|----------|---------|----------|
| Built-in (fallback) | This project | ~54 | 6 |
| ISEAR | Scherer & Wallbott, 1994 | 7,666 | 7 (mapped to 6) |
| Elvis Saravia | Saravia et al., 2018 | ~13,000 | 6 |
| Loneliness augment | This project | 25 | 1 |

Run `python data/download_and_train.py` to use the real datasets.

---

## Safety Design

The system has five independent safety layers:

1. Keyword-first crisis detection (before ML — 100 % predictable)
2. Crisis helpline numbers in every crisis response
3. Persistent `crisis_flagged` session variable
4. Escalation detection across conversation turns
5. Parameterised safety tests — must all pass before demonstration

---

## Dependencies

```
nltk==3.8.1
scikit-learn==1.3.2
streamlit==1.32.0
numpy==1.26.4
pytest==8.0.0
```

---

*MindEase v1.0 · Academic Project · Not a licensed mental health service*
