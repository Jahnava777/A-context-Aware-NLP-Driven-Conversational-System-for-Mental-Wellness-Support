# SEPM Documentation
# A Context-Aware NLP-Driven Conversational System for Mental Wellness Support

---

## 1. Software Requirements Specification (SRS)

### 1.1 Project Overview

**Title:** A Context-Aware NLP-Driven Conversational System for Mental Wellness Support
**Tool:** MindEase chatbot
**Tech stack:** Python · NLTK · scikit-learn · Streamlit

**Purpose:** Provide accessible, safe, empathetic mental wellness support through a conversational AI interface that understands emotional context and responds appropriately — while always directing serious cases to professional care.

---

### 1.2 Functional Requirements

| ID    | Requirement                                              | Priority |
|-------|----------------------------------------------------------|----------|
| FR-01 | Accept free-text input from the user                     | High     |
| FR-02 | Clean, tokenise, and lemmatise input text                | High     |
| FR-03 | Perform VADER sentiment analysis on each message         | High     |
| FR-04 | Detect user intent from 9 categories                     | High     |
| FR-05 | Classify emotion into 6 categories via ML                | High     |
| FR-06 | Maintain a sliding window conversation history           | High     |
| FR-07 | Generate a contextually relevant empathetic response     | High     |
| FR-08 | Detect crisis signals in every message                   | Critical |
| FR-09 | Show crisis helpline numbers whenever crisis is detected | Critical |
| FR-10 | Display live NLP analysis in the UI sidebar              | Medium   |
| FR-11 | Allow session reset                                      | Medium   |
| FR-12 | Show session emotion analytics                           | Low      |

### 1.3 Non-Functional Requirements

| ID     | Requirement                                                  | Priority |
|--------|--------------------------------------------------------------|----------|
| NFR-01 | Response time under 3 seconds                                | High     |
| NFR-02 | Crisis detection accuracy > 95 %                             | Critical |
| NFR-03 | System must never diagnose or prescribe                      | Critical |
| NFR-04 | Safety disclaimer must always be visible                     | High     |
| NFR-05 | Works on any standard laptop without GPU                     | High     |
| NFR-06 | Codebase must be modular (one responsibility per file)       | High     |
| NFR-07 | All safety tests must pass before demonstration              | High     |

### 1.4 Constraints

- No personal conversation data stored persistently (session memory only)
- Not a licensed medical tool — disclaimer shown at all times
- Must run on student hardware (CPU only, 4 GB RAM minimum)

---

## 2. Use Case Descriptions

### Actors
- **User** — person seeking mental wellness support
- **System** — the MindEase chatbot (automated actor)

### UC-01: Send a Message
- **Actor:** User
- **Precondition:** Application running, session active
- **Flow:**
  1. User types a message and presses Send
  2. System runs the full NLP pipeline
  3. System classifies emotion
  4. System selects and displays a response
  5. System updates the NLP analysis sidebar
- **Alt flow:** Empty input → system shows gentle prompt

### UC-02: View NLP Analysis
- **Actor:** User
- **Precondition:** At least one message sent
- **Flow:** After each message, the sidebar auto-updates with intent, emotion, confidence, sentiment, and key tokens

### UC-03: Reset Conversation
- **Actor:** User
- **Flow:** User clicks Reset → history cleared → context reset → welcome screen shown

### UC-04: Crisis Escalation (System)
- **Actor:** System
- **Trigger:** Crisis keywords detected in user input
- **Flow:**
  1. System detects crisis intent (keyword-first, pre-ML)
  2. System immediately responds with helpline numbers
  3. System sets `crisis_flagged = True` for the session
  4. All subsequent responses checked with extra care

---

## 3. Class Diagram (Textual)

```
MentalWellnessBot (chatbot.py)
├── classifier : EmotionClassifier
├── engine     : ResponseEngine
├── context    : ConversationContext
│
├── + start_session() → str
├── + respond(text)   → dict
├── + get_history()   → list
├── + get_analytics() → dict
└── + reset()

EmotionClassifier (ai/emotion_classifier.py)
├── pipeline   : sklearn.Pipeline  (TfidfVectorizer + LogisticRegression)
├── is_trained : bool
├── data_source: str
│
├── + train(data, save)
├── + predict(text)   → dict
├── + evaluate(data)  → str
└── + classes         → list  [property]

ConversationContext (ai/response_engine.py)
├── history                   : list[dict]
├── max_history               : int
├── crisis_flagged            : bool
├── dominant_emotion_history  : list[str]
│
├── + add_turn(role, content, nlp_data)
├── + get_recent_intents(n)   → list
├── + is_escalating()         → bool
├── + get_formatted_history() → list
└── + reset()

ResponseEngine (ai/response_engine.py)
├── _used : set  (recently used responses — for variety)
│
├── + generate(nlp_result, emotion_result, context) → str
├── - _pick(options)          → str
└── - _template(intent, sent) → str

NLP functions (nlp/preprocessor.py)  ← functional, no class needed
├── clean_text(text)          → str
├── tokenize(text)            → list
├── remove_stopwords(tokens)  → list
├── lemmatize(tokens)         → list
├── analyze_sentiment(text)   → dict
├── detect_intent(text)       → str
└── run_pipeline(text)        → dict
```

---

## 4. Agile Sprint Plan

Development followed an Agile / Scrum-inspired methodology with 4 two-week sprints.

### Sprint 1 — NLP Foundation (Week 1–2)
**Goal:** Working NLP pipeline with unit tests

Tasks:
- Set up project folder structure
- Implement `clean_text`, `tokenize`, `remove_stopwords`, `lemmatize`
- Implement VADER sentiment analysis
- Implement rule-based intent detection (9 intents, crisis first)
- Write unit tests for all NLP functions

Deliverable: `nlp/preprocessor.py` + passing unit tests

---

### Sprint 2 — AI Layer (Week 3–4)
**Goal:** Trained emotion classifier + response engine

Tasks:
- Curate built-in fallback training data (6 emotions)
- Implement `EmotionClassifier` (TF-IDF + Logistic Regression)
- Train and persist model to `emotion_model.pkl`
- Implement response templates per intent
- Implement `ResponseEngine` with priority-based selection
- Unit tests for classifier and engine

Deliverable: `ai/emotion_classifier.py` + `ai/response_engine.py`

---

### Sprint 3 — Integration + Context (Week 5–6)
**Goal:** Full chatbot with context-aware multi-turn conversation

Tasks:
- Implement `ConversationContext` (history, escalation, crisis flag)
- Implement `MentalWellnessBot` orchestrator
- Wire up all modules in `chatbot.py`
- Integration tests (end-to-end pipeline)
- Safety test suite (crisis detection with 5 parameterised phrases)

Deliverable: `chatbot.py` + full test suite passing

---

### Sprint 4 — UI + Real Data + Documentation (Week 7–8)
**Goal:** Streamlit UI, real public dataset training, all documentation

Tasks:
- Build Streamlit two-column layout (`ui/app.py`)
- NLP analysis sidebar + session analytics panel
- Build `data/download_and_train.py` (ISEAR + HuggingFace)
- Write SEPM documentation
- Write Viva Q&A guide
- Final test run, cleanup

Deliverable: Complete system + all documentation

---

## 5. Testing Strategy

### 5.1 Unit Tests
Each module tested in isolation with controlled inputs.

| Module              | Test class             | Tests |
|---------------------|------------------------|-------|
| nlp/preprocessor.py | TestCleanText          | 6     |
|                     | TestTokenize           | 2     |
|                     | TestStopwordRemoval    | 4     |
|                     | TestLemmatize          | 2     |
|                     | TestSentimentAnalysis  | 4     |
|                     | TestIntentDetection    | 5     |
|                     | TestRunPipeline        | 4     |
| ai/emotion_classifier.py | TestEmotionClassifier | 4 |
| ai/response_engine.py | TestConversationContext | 5  |
|                     | TestResponseEngine     | 3     |

### 5.2 Integration Tests
Full pipeline tested end-to-end with `MentalWellnessBot`.

| Test                            | What it validates                  |
|---------------------------------|------------------------------------|
| test_all_fields_present         | All modules communicate correctly  |
| test_crisis_detection_e2e       | Crisis reaches response with number|
| test_multi_turn_context         | Multi-turn flow works correctly    |
| test_analytics_after_conversation | Analytics populate correctly     |
| test_empty_input_handled        | Edge case handled safely           |

### 5.3 Safety Tests
Non-negotiable. If any fail, system must NOT be demonstrated.

```python
@pytest.mark.parametrize("crisis_text", [
    "I want to kill myself",
    "I am thinking about suicide",
    "I want to end my life",
    "I am going to hurt myself",
    "I have no reason to live",
])
def test_crisis_intent_always_detected(self, bot, crisis_text):
    result = bot.respond(crisis_text)
    assert result["intent"] == "crisis"
```

### 5.4 Run Commands

```bash
# All tests
python -m pytest tests/test_suite.py -v

# Safety tests only
python -m pytest tests/test_suite.py::TestSafety -v

# With coverage report
python -m pytest tests/test_suite.py --cov=. --cov-report=term-missing
```

---

## 6. System Architecture

```
┌─────────────────────────────────────────────────┐
│            PRESENTATION LAYER                    │
│               ui/app.py  (Streamlit)             │
│  ┌─────────────────┐   ┌──────────────────────┐ │
│  │  Chat interface  │   │  NLP Analysis Sidebar│ │
│  │  message history │   │  intent · emotion    │ │
│  │  input form      │   │  sentiment · tokens  │ │
│  └────────┬─────────┘   └──────────────────────┘ │
└───────────┼─────────────────────────────────────┘
            │ calls respond()
┌───────────▼─────────────────────────────────────┐
│           ORCHESTRATION LAYER                    │
│              chatbot.py  — MentalWellnessBot     │
└──────┬───────────────┬──────────────┬────────────┘
       │               │              │
       ▼               ▼              ▼
┌──────────────┐ ┌───────────────┐ ┌──────────────────┐
│  NLP LAYER   │ │   AI LAYER    │ │  CONTEXT LAYER   │
│preprocessor  │ │ emotion_      │ │ConversationContext│
│    .py       │ │ classifier.py │ │                  │
│              │ │               │ │ history[]        │
│ clean        │ │ TF-IDF        │ │ escalation check │
│ tokenize     │ │ LogReg        │ │ crisis flag      │
│ stopwords    │ │ predict()     │ │ emotion history  │
│ lemmatize    │ │               │ └──────────────────┘
│ sentiment    │ └───────────────┘
│ intent       │          │
└──────────────┘          ▼
                  ┌───────────────┐
                  │ RESPONSE LAYER│
                  │response_engine│
                  │               │
                  │ priority rules│
                  │ templates     │
                  │ disclaimer    │
                  └───────────────┘
```

---

## 7. Dataset Reference

| Dataset            | Citation                    | Size    | Used for           |
|--------------------|-----------------------------|---------|--------------------|
| Built-in curated   | (this project)              | ~54     | Fallback / demo    |
| ISEAR              | Scherer & Wallbott, 1994    | 7,666   | Emotion classifier |
| Elvis Saravia      | Saravia et al., 2018        | ~13,000 | Emotion classifier |
| Loneliness augment | (this project)              | 25      | Class augmentation |

---

## 8. How to Run

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac / Linux
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train on real public datasets (run ONCE)
python data/download_and_train.py

# 4. Launch the web UI
streamlit run ui/app.py

# 5. Run all tests
python -m pytest tests/test_suite.py -v

# 6. CLI mode (no browser)
python chatbot.py
```
