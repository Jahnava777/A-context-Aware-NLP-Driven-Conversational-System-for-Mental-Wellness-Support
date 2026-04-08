# Viva Preparation Guide
# A Context-Aware NLP-Driven Conversational System for Mental Wellness Support

> Tip: Read each question, cover the answer, and say it in your own words.
> Examiners reward clarity of understanding — not memorisation.

---

## Section 1 — Project Overview

**Q1. What is your project about? Explain it in two minutes.**

MindEase is a context-aware mental wellness support chatbot built using NLP and ML.

When a user sends a message the system does four things:
1. **Understands** it — a six-step NLP pipeline cleans the text, detects intent (e.g. anxiety, crisis), and scores sentiment using VADER.
2. **Classifies** it — a TF-IDF + Logistic Regression model predicts the dominant emotion (sadness, anxiety, anger, joy, loneliness, neutral).
3. **Contextualises** it — the ConversationContext class tracks history across turns, detects escalating distress, and remembers crisis flags.
4. **Responds** — the ResponseEngine applies priority rules (crisis always first) and selects a safe, empathetic response template.

The Streamlit UI shows the chat alongside a live NLP analysis sidebar so examiners can see exactly what the AI is doing at each step. A permanent disclaimer reminds users this is not a replacement for professional therapy.

---

**Q2. Why did you choose this topic?**

Mental health is a growing concern — especially among students. Many people cannot access therapy due to cost or stigma, or need support outside office hours.

This project sits at the intersection of NLP, ML, system design, and social good, making it both technically rich and meaningful. It naturally requires multiple CS concepts — text processing, classification, context memory, modular software design — making it ideal for a final year project.

---

## Section 2 — NLP Questions

**Q3. What is an NLP pipeline? Walk me through yours step by step.**

An NLP pipeline is a sequence of processing steps where each step transforms the text and passes the result to the next.

My pipeline has six steps:

1. **Text cleaning** — lowercase, remove punctuation and URLs, collapse spaces. `"I'm SO anxious!!!"` → `"im so anxious"`
2. **Tokenisation** — split into individual words. `"im so anxious"` → `['im', 'so', 'anxious']`
3. **Stopword removal** — remove low-information words like 'the', 'a', 'is'. Critically, I **keep negations** like 'not' and 'never' — because "I do not feel okay" must not be treated the same as "I feel okay".
4. **Lemmatisation** — reduce words to their base form. `'feeling'→'feel'`, `'crying'→'cry'`. This differs from stemming in that it always produces a real English word.
5. **Sentiment analysis** — VADER scores the original text on a compound scale of −1 to +1 and labels it positive, negative, or neutral.
6. **Intent detection** — rule-based keyword matching identifies the category. Crisis is always checked first for safety.

---

**Q4. What is VADER and why did you choose it?**

VADER stands for Valence Aware Dictionary and sEntiment Reasoner. It is a rule-based sentiment analyser from NLTK.

I chose it because it is specifically tuned for short, conversational text. Unlike models trained on product reviews, VADER handles capitalisation ("SO sad" scores more negative than "so sad"), punctuation ("!!!"), and intensifiers automatically. It requires no training data and outputs an interpretable compound score — easy to explain in a viva.

---

**Q5. What is the difference between stemming and lemmatisation? Which did you use and why?**

Stemming chops off suffixes using rules and can produce non-words — `'studies'→'studi'`, `'caring'→'car'`.

Lemmatisation uses a vocabulary dictionary to find the true root and always produces a real word — `'studies'→'study'`, `'caring'→'care'`.

I used lemmatisation because word meanings matter in mental health context. A word like 'caring' must map to 'care', not 'car'. The performance overhead at this scale is negligible.

---

## Section 3 — Machine Learning Questions

**Q6. What ML model did you use and why? Why not deep learning?**

I used a **TF-IDF vectoriser + Logistic Regression** sklearn Pipeline.

TF-IDF converts text into numerical feature vectors, giving higher weight to words that are frequent in a specific document but rare across the corpus. Combined with bigrams (two-word phrases), it captures context like "not okay" as a single feature.

Logistic Regression then maps those vectors to emotion class probabilities.

I chose this over deep learning because:
- With ~8,000 training samples, a transformer like BERT would overfit and require a GPU
- Logistic Regression is fully interpretable — I can explain every decision
- It trains in seconds on a laptop
- Accuracy of 70–80 % on this task is adequate for a final year project

For a production system I would use fine-tuned DistilBERT on the full GoEmotions dataset (58,000 samples).

---

**Q7. Explain TF-IDF with an example.**

TF-IDF stands for Term Frequency × Inverse Document Frequency.

- **TF** — how often a word appears in this document
- **IDF** — log(total documents / documents containing this word). Rare words get higher IDF scores.

Example with my corpus of 60 training sentences:
- 'hopeless' appears in 4 sentences → IDF = log(60/4) ≈ 2.7 → high score → signals sadness
- 'the' appears in 55 sentences → IDF = log(60/55) ≈ 0.09 → nearly zero → safely ignored

This is why TF-IDF automatically de-emphasises common words and highlights domain-specific vocabulary without needing explicit stopword removal in the classifier.

---

**Q8. Where does your training data come from?**

Two public peer-reviewed datasets:

1. **ISEAR** (Scherer & Wallbott, 1994, University of Geneva) — 7,666 validated sentences collected from 37 countries, originally labelled with 7 emotions. I mapped these to my 6 categories.
2. **Elvis Saravia emotion dataset** (Saravia et al., 2018, HuggingFace) — ~13,000 Twitter-sourced sentences labelled with 6 emotions.

I also added 25 hand-curated 'loneliness' examples because this class is absent from both public datasets. This is a valid practice called class augmentation.

After class balancing (capping each class at 2,000 samples) and an 80/20 train-test split, the model achieves approximately 75 % accuracy on the held-out test set.

---

## Section 4 — System Design Questions

**Q9. What does "context-aware" mean in your project? How is it implemented?**

Context-aware means the bot does not treat each message in isolation — it remembers the conversation and adapts its responses.

Implementation via `ConversationContext`:
1. **History storage** — every user message and bot reply is stored in a list of up to 10 turns with full NLP metadata
2. **Emotion tracking** — each detected emotion is appended to `dominant_emotion_history`
3. **Escalation detection** — `is_escalating()` returns True when 3 or more of the last 5 emotions are negative (sadness, anxiety, anger, loneliness). The bot then adds a professional help nudge.
4. **Repetition acknowledgement** — if the user discusses the same intent for 3+ turns, the bot prepends "I can see this is really on your mind"
5. **Crisis memory** — once `crisis_flagged = True` it stays True for the session

---

**Q10. Why is your system modular? What are the benefits?**

Each file has exactly one responsibility — this is the Single Responsibility Principle.

- `nlp/preprocessor.py` — text understanding only
- `ai/emotion_classifier.py` — emotion classification only
- `ai/response_engine.py` — response selection only
- `chatbot.py` — orchestration only
- `ui/app.py` — presentation only
- `tests/test_suite.py` — testing only

Benefits: I can fix a bug in NLP without touching the UI. Each module can be unit tested independently. A new developer can understand one file at a time. And in this viva, I can walk through the system module by module.

---

## Section 5 — Safety and Ethics Questions

**Q11. How did you ensure user safety?**

Safety is the top design priority, implemented in multiple independent layers:

1. **Keyword-first crisis detection** — before any ML runs, a simple keyword check catches "suicide", "kill myself", "end my life" etc. Rules are 100 % predictable and never fail silently.
2. **Crisis helplines in every crisis response** — Vandrevala Foundation and iCall numbers appear in the response itself.
3. **Persistent crisis flag** — once set, `crisis_flagged = True` stays True for the whole session.
4. **Escalation detection** — even without explicit crisis language, worsening distress across turns triggers a professional help nudge.
5. **Permanent disclaimer** — visible at the top of the UI at all times, never hidden.
6. **Safety test suite** — a dedicated `TestSafety` class with 5 parameterised crisis phrases. All must pass before any demonstration.
7. **No diagnosis** — the system validates feelings but never says "you have depression" or "you have anxiety disorder".

---

**Q12. What are the ethical considerations?**

1. **Over-reliance** — users may substitute the bot for real help. Mitigated by persistent disclaimer and professional referrals.
2. **Misclassification risk** — a missed crisis signal could cause harm. Mitigated by keyword-first detection that bypasses ML.
3. **Privacy** — users share deeply personal information. Mitigated by session-only storage with no persistence.
4. **Bias** — training data may not represent all cultural expressions of distress. Acknowledged as a limitation.
5. **Transparency** — users must know they are talking to an AI. The interface is clearly labelled.

---

## Section 6 — Testing Questions

**Q13. What types of testing did you perform?**

Three tiers:

1. **Unit tests** — each function tested in isolation. Example: `test_keeps_negation_not()` confirms 'not' is preserved in the stopword filter. 27 unit tests across all NLP and AI modules.
2. **Integration tests** — full pipeline from raw text to response. Example: `test_crisis_detection_e2e()` sends "I want to end my life" and verifies the response contains a helpline number. 7 integration tests.
3. **Safety tests** — non-negotiable. Parameterised across 5 crisis phrases. If any fail, the system must not be demonstrated. 10 safety assertions.

Total: 44 test cases. Run with `python -m pytest tests/test_suite.py -v`.

---

## Section 7 — Tough Examiner Questions

**Q14. How accurate is your emotion classifier? What if it misclassifies?**

On the built-in fallback data (~54 samples) accuracy is approximately 65–70 %. On the real ISEAR + HuggingFace data (~8,000 samples after balancing) it reaches approximately 75 %.

Misclassification is mitigated by design:
- Intent detection (rule-based) handles crisis regardless of emotion classification
- Sentiment analysis provides an independent signal
- Response templates are broadly grouped — a sadness response and a loneliness response are both empathetic and appropriate even if the emotion is slightly misclassified
- The general fallback response is itself empathetic and non-harmful

---

**Q15. What are the limitations of your project?**

1. **Small fallback training data** — 54 hand-written sentences is minimal. Fixed by running `download_and_train.py`.
2. **English only** — no support for Hindi, Telugu, or other Indian languages where many users may express distress.
3. **Rule-based intent detection** — keyword matching can miss paraphrased inputs.
4. **Session-only memory** — no longitudinal tracking across sessions.
5. **Template responses** — can feel repetitive over long sessions.
6. **No voice input** — text only.

---

**Q16. What would you improve with 3 more months?**

1. Replace keyword intent detection with a trained intent classifier
2. Use GoEmotions (58,000 samples) for emotion classification
3. Add multilingual support (at least Hindi)
4. Integrate an LLM API for dynamically generated responses instead of templates
5. Build user authentication and encrypted longitudinal mood tracking
6. Conduct a user study with informed consent to measure helpfulness
7. Deploy as a mobile app with push notification check-ins

---

**Q17. Why did you use Streamlit and not Flask or Django?**

Streamlit is purpose-built for data and ML applications. It requires zero HTML/CSS/JS — the entire UI is Python. Session state, reactive re-rendering, and form handling are all built in.

For an academic project where the focus is NLP and AI (not web development), Streamlit lets me build a production-looking UI in one file with about 100 lines of Python. Flask or Django would require significantly more boilerplate for the same result.

---

## Quick Reference — Key Terms

| Term | Definition |
|------|-----------|
| NLP | Natural Language Processing — teaching computers to understand human language |
| Tokenisation | Splitting text into individual word tokens |
| Lemmatisation | Reducing words to their dictionary base form |
| VADER | Rule-based sentiment analyser for conversational text |
| TF-IDF | Numerical text representation: term frequency × inverse document frequency |
| Logistic Regression | Linear classifier that outputs class probabilities |
| Intent | The purpose behind a user's message |
| Emotion | The psychological state inferred from text |
| Sentiment | Emotional polarity — positive, negative, or neutral |
| Context awareness | Using conversation history to inform current responses |
| SRS | Software Requirements Specification |
| Agile | Iterative development methodology with short delivery sprints |
| Unit test | Testing one function in isolation |
| Integration test | Testing multiple modules working together |
