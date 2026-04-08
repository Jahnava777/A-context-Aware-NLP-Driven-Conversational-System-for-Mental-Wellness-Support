"""
nlp/preprocessor.py
===================
NLP Pipeline Module

Handles every text-understanding step BEFORE the AI makes decisions:
  Step 1 — Text cleaning
  Step 2 — Tokenization
  Step 3 — Stopword removal  (keeps negations like "not", "never")
  Step 4 — Lemmatization
  Step 5a — Sentiment analysis (VADER)
  Step 5b — Intent detection  (rule-based, crisis checked first)

Entry point for the rest of the system:
    from nlp.preprocessor import run_pipeline
    result = run_pipeline("I feel really anxious about exams")
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer


# ---------------------------------------------------------------------------
# Download required NLTK data (safe to call multiple times)
# ---------------------------------------------------------------------------

def _download_nltk():
    for resource in ['punkt', 'punkt_tab', 'stopwords',
                     'wordnet', 'omw-1.4', 'vader_lexicon']:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

_download_nltk()


# ---------------------------------------------------------------------------
# Step 1 — Text Cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """
    Normalise raw user input for downstream processing.

    Operations (in order):
      - lowercase
      - strip leading/trailing whitespace
      - remove URLs (http/https/www)
      - keep only letters and spaces
      - collapse multiple spaces to one

    Example:
        "I'm feeling SO sad... :("  →  "im feeling so sad"
    """
    text = text.lower().strip()
    text = re.sub(r"http\S+|www\S+", " ", text)   # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)          # letters + spaces only
    text = re.sub(r"\s+", " ", text).strip()        # collapse spaces
    return text


# ---------------------------------------------------------------------------
# Step 2 — Tokenisation
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list:
    """
    Split a cleaned string into a list of word tokens.

    Example:
        "im feeling so anxious"  →  ['im', 'feeling', 'so', 'anxious']
    """
    return word_tokenize(text)


# ---------------------------------------------------------------------------
# Step 3 — Stopword Removal
# ---------------------------------------------------------------------------

# Words removed from English stoplist — critical in mental health context.
# "I do NOT feel okay"  ≠  "I feel okay"
_KEEP_NEGATIONS = {
    "not", "no", "never", "nothing", "nobody", "neither",
    "nor", "cannot", "cant", "dont", "wont", "wouldnt",
    "shouldnt", "couldnt", "isnt", "wasnt", "hasnt"
}


def remove_stopwords(tokens: list) -> list:
    """
    Remove low-information function words while preserving negations.

    Example:
        ['i', 'feel', 'very', 'anxious', 'today']
        →  ['feel', 'anxious', 'today']
    """
    stop_words = set(stopwords.words("english")) - _KEEP_NEGATIONS
    return [t for t in tokens if t not in stop_words]


# ---------------------------------------------------------------------------
# Step 4 — Lemmatisation
# ---------------------------------------------------------------------------

def lemmatize(tokens: list) -> list:
    """
    Reduce each token to its dictionary base form.
    Lemmatisation (vs stemming) always produces a real English word.

    Example:
        ['feeling', 'anxious', 'crying', 'studies']
        →  ['feel', 'anxious', 'cry', 'study']
    """
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


# ---------------------------------------------------------------------------
# Step 5a — Sentiment Analysis (VADER)
# ---------------------------------------------------------------------------

def analyze_sentiment(text: str) -> dict:
    """
    Score the emotional polarity of raw (uncleaned) text using VADER.

    VADER is chosen because it is tuned for short, conversational text and
    handles capitalisation, punctuation, and intensifiers automatically.

    Compound score interpretation:
        >= +0.05  →  positive
        <= -0.05  →  negative
        else      →  neutral

    Returns a dict with keys: neg, neu, pos, compound, label.

    Example:
        "I feel really hopeless"
        →  {'neg':0.45, 'neu':0.55, 'pos':0.0,
             'compound':-0.72, 'label':'negative'}
    """
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    scores["label"] = label
    return scores


# ---------------------------------------------------------------------------
# Step 5b — Intent Detection
# ---------------------------------------------------------------------------

# Keyword lists per intent.
# DESIGN DECISION: rule-based (not ML) for intent detection because:
#   1. Crisis keywords must NEVER be missed — rules are 100% predictable.
#   2. Rules are transparent and easy to audit.
#   3. No training data required for this layer.

_INTENT_KEYWORDS = {
    "crisis": [
        "suicide", "kill myself", "end my life", "want to die",
        "self harm", "hurt myself", "no reason to live", "overdose",
        "dont want to live", "take my life", "not worth living"
    ],
    "anxiety": [
        "anxious", "anxiety", "panic", "panic attack", "worried",
        "nervous", "fear", "scared", "overwhelmed", "stress", "stressed",
        "overthinking", "cant breathe", "heart racing"
    ],
    "depression": [
        "depressed", "depression", "hopeless", "worthless", "empty",
        "sad", "lonely", "alone", "cry", "crying", "no point", "numb",
        "meaningless", "giving up", "cant go on"
    ],
    "sleep": [
        "cant sleep", "insomnia", "nightmares", "tired", "exhausted",
        "no energy", "fatigue", "wake up", "sleep", "restless"
    ],
    "relationships": [
        "breakup", "divorce", "fight", "argument", "family", "friend",
        "relationship", "partner", "boyfriend", "girlfriend", "betrayed"
    ],
    "work_stress": [
        "work", "job", "boss", "career", "fired", "exam", "college",
        "assignment", "deadline", "study", "university", "pressure", "grades"
    ],
    "positive": [
        "happy", "better", "good", "great", "grateful", "thank",
        "improved", "hopeful", "fine", "okay", "well", "excited"
    ],
    "greeting": [
        "hello", "hi", "hey", "good morning", "good evening", "howdy", "sup"
    ],
    "help": [
        "help", "advice", "suggest", "what should", "how do i",
        "tips", "resources", "support", "guide"
    ],
}


def detect_intent(text: str) -> str:
    """
    Identify the dominant intent in the user's message.

    Priority order:
      1. crisis  — always checked first (safety requirement)
      2. all other intents by keyword match score
      3. "general"  — fallback when nothing matches

    Uses the original (uncleaned) text so that multi-word phrases like
    "kill myself" are matched correctly.

    Example:
        "I feel so hopeless and can't sleep"  →  "depression"
    """
    text_lower = text.lower()

    # Safety-critical: crisis is always first
    for kw in _INTENT_KEYWORDS["crisis"]:
        if kw in text_lower:
            return "crisis"

    # Score remaining intents
    scores = {}
    for intent, keywords in _INTENT_KEYWORDS.items():
        if intent == "crisis":
            continue
        count = sum(1 for kw in keywords if kw in text_lower)
        if count > 0:
            scores[intent] = count

    if scores:
        return max(scores, key=scores.get)

    return "general"


# ---------------------------------------------------------------------------
# Full Pipeline (convenience function used by chatbot.py)
# ---------------------------------------------------------------------------

def run_pipeline(text: str) -> dict:
    """
    Run all NLP steps on raw user input and return a structured result.

    NOTE: sentiment and intent are computed on the ORIGINAL text (not the
    cleaned version) so that VADER and keyword patterns work correctly.
    The cleaned tokens are used for feature engineering in the classifier.

    Returns:
        {
            'original':  str,   # raw input as typed
            'cleaned':   str,   # after clean_text()
            'tokens':    list,  # after remove_stopwords + lemmatize
            'sentiment': dict,  # VADER scores + 'label'
            'intent':    str,   # detected intent category
        }

    Example:
        run_pipeline("I'm feeling SO anxious about my exams!!!")
        →  {
               'original':  "I'm feeling SO anxious about my exams!!!",
               'cleaned':   "im feeling so anxious about my exams",
               'tokens':    ['feel', 'anxious', 'exam'],
               'sentiment': {'compound': -0.42, 'label': 'negative', ...},
               'intent':    'anxiety'
           }
    """
    cleaned   = clean_text(text)
    tokens    = tokenize(cleaned)
    tokens    = remove_stopwords(tokens)
    tokens    = lemmatize(tokens)
    sentiment = analyze_sentiment(text)    # original text → VADER
    intent    = detect_intent(text)        # original text → keyword match

    return {
        "original":  text,
        "cleaned":   cleaned,
        "tokens":    tokens,
        "sentiment": sentiment,
        "intent":    intent,
    }


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        "I'm feeling really anxious about my exams",
        "I want to kill myself, nothing matters anymore",
        "I had a great day today!",
        "I can't sleep and feel so alone",
        "Hello there, how are you?",
    ]
    for s in samples:
        r = run_pipeline(s)
        print(f"\nInput:     {r['original']}")
        print(f"Intent:    {r['intent']}")
        print(f"Sentiment: {r['sentiment']['label']} "
              f"(compound={r['sentiment']['compound']:.2f})")
        print(f"Tokens:    {r['tokens']}")
