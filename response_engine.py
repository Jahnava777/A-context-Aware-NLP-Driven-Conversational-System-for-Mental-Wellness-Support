"""
ai/response_engine.py
=====================
Response Engine + Conversation Context

Two classes:

    ConversationContext
        Stores and analyses the conversation history.
        Detects escalating distress and persistent crisis signals.

    ResponseEngine
        Selects a safe, empathetic, context-aware response given the
        combined output of the NLP pipeline and emotion classifier.

Response selection priority:
    1. Crisis intent        → immediate helpline response (non-negotiable)
    2. Post-crisis follow-up → safety check if compound score still negative
    3. Escalation detected  → professional help nudge appended
    4. Intent + Sentiment   → matched template
    5. General fallback     → open empathetic prompt
"""

import random
from typing import List, Dict


# ---------------------------------------------------------------------------
# Response Templates
# ---------------------------------------------------------------------------
# Organised by intent, then by sentiment where further granularity is needed.
# Multiple options per bucket give natural variation across turns.

RESPONSES = {

    # ── Crisis (always overrides everything else) ──────────────────────────
    "crisis": [
        (
            "I am really concerned about what you have just shared. "
            "Please know that you matter deeply.\n\n"
            "**Please reach out immediately:**\n"
            "- Vandrevala Foundation: **1860-2662-345** (24 / 7)\n"
            "- iCall: **9152987821**\n"
            "- iMind: **040-44 710 000**\n\n"
            "These are real people who care and can help right now. "
            "Would you like to tell me a little about what has been happening?"
        ),
        (
            "What you are feeling right now sounds incredibly painful, "
            "and I want you to know — you are not alone in this.\n\n"
            "**Please contact a crisis helpline right now:**\n"
            "- Vandrevala Foundation: **1860-2662-345**\n"
            "- iCall: **9152987821**\n\n"
            "They are available 24 hours a day. Can you tell me what has brought you to this point?"
        ),
    ],

    # ── Anxiety ───────────────────────────────────────────────────────────
    "anxiety": {
        "negative": [
            (
                "It sounds like your mind is carrying a very heavy load right now. "
                "Anxiety can feel so overwhelming — like your thoughts will not give "
                "you a moment of peace. That is genuinely exhausting.\n\n"
                "One technique that can help in the moment: **box breathing** — "
                "inhale for 4 counts, hold for 4, exhale for 4, hold for 4. "
                "It activates your parasympathetic nervous system and slows the spiral.\n\n"
                "What has been worrying you the most?"
            ),
            (
                "I hear you. Anxiety has a way of making everything feel urgent "
                "and threatening at once. You are not weak for feeling this — "
                "it is your nervous system trying to protect you.\n\n"
                "Would it help to talk through exactly what is on your mind? "
                "Sometimes naming the worry takes away some of its power."
            ),
            (
                "Feeling overwhelmed is a real and valid experience. "
                "Your feelings make complete sense.\n\n"
                "A grounding technique many people find useful: name "
                "**5 things you can see, 4 you can touch, 3 you can hear**. "
                "It anchors you to the present moment.\n\n"
                "What is the biggest source of stress for you right now?"
            ),
        ],
        "neutral": [
            (
                "It sounds like something is making you uneasy. "
                "Anxiety does not always announce itself loudly — sometimes "
                "it is just a quiet hum of unease.\n\n"
                "Would you like to talk about what is on your mind?"
            ),
        ],
    },

    # ── Depression / Sadness ──────────────────────────────────────────────
    "depression": {
        "negative": [
            (
                "I am really glad you felt safe enough to share this. "
                "Feeling hopeless or empty is one of the most painful human "
                "experiences, and you are bravely putting it into words.\n\n"
                "Depression lies to us. It tells us things will never get better, "
                "that we are alone, that we are a burden. Those are symptoms, not truths.\n\n"
                "Can you tell me about one small thing — even tiny — that felt "
                "even slightly okay today?"
            ),
            (
                "What you are describing sounds really heavy. Carrying that kind of "
                "weight is exhausting, and you do not have to carry it alone.\n\n"
                "Have you been able to talk to anyone in your life about how you have "
                "been feeling? Sometimes saying it out loud is an important first step."
            ),
            (
                "I hear the pain in what you have shared. Those feelings are real "
                "and they deserve to be taken seriously — including by a professional "
                "who can truly support you through this.\n\n"
                "In the meantime, I am here. What has been going on for you?"
            ),
        ],
    },

    # ── Loneliness ────────────────────────────────────────────────────────
    "loneliness": {
        "negative": [
            (
                "Loneliness can feel like being invisible — like the world is "
                "moving around you but nobody quite sees you. That ache is very real.\n\n"
                "I want you to know: reaching out — even here — takes courage. "
                "You are not as alone as it feels right now.\n\n"
                "What makes you feel most disconnected from others?"
            ),
            (
                "Feeling like no one understands you is one of the most painful "
                "experiences there is. I hear you.\n\n"
                "Sometimes loneliness comes from circumstances — a new place, "
                "losing someone — and sometimes from feeling fundamentally different. "
                "Which feels closer to your experience?"
            ),
        ],
    },

    # ── Sleep ─────────────────────────────────────────────────────────────
    "sleep": {
        "negative": [
            (
                "Sleep problems and emotional wellbeing are deeply connected — "
                "they often make each other worse. Poor sleep leaves us emotionally "
                "raw, and distress keeps us awake.\n\n"
                "A few evidence-based tips:\n"
                "- Keep your sleep and wake time consistent, even on weekends\n"
                "- Avoid screens 30 minutes before bed\n"
                "- Write tomorrow's worries down before you try to sleep\n\n"
                "How long has sleep been a struggle for you?"
            ),
        ],
    },

    # ── Work / Academic Stress ────────────────────────────────────────────
    "work_stress": {
        "negative": [
            (
                "Academic and work pressure can feel absolutely crushing. "
                "The gap between where you are and where you feel you should be "
                "can seem enormous.\n\n"
                "Let us try to break it down: what is the single most pressing "
                "thing on your plate right now?"
            ),
            (
                "Stress about exams, deadlines, and the future is incredibly common — "
                "but that does not make it any less hard to bear.\n\n"
                "One thing that often helps: separate the **urgent** from the "
                "**important**. What absolutely must happen today, and what can wait?"
            ),
        ],
    },

    # ── Relationships ─────────────────────────────────────────────────────
    "relationships": {
        "negative": [
            (
                "Relationship pain — whether a breakup, family conflict, or a "
                "falling out with a friend — touches something very deep in us. "
                "We are wired for connection, so when those bonds are strained it "
                "genuinely hurts.\n\n"
                "Would you like to tell me more about what has been happening?"
            ),
        ],
    },

    # ── Positive ──────────────────────────────────────────────────────────
    "positive": [
        (
            "That is wonderful to hear! I am really glad things are going better "
            "for you. What has been contributing to feeling this way? "
            "Understanding what helps is worth holding onto for harder times."
        ),
        (
            "I love hearing this. You deserve to feel good! "
            "Is there something specific that has lifted your spirits, "
            "or has it been a gradual shift?"
        ),
    ],

    # ── Greeting ──────────────────────────────────────────────────────────
    "greeting": [
        (
            "Hello! I am here to listen and support you. "
            "This is a safe space — you can share whatever is on your mind.\n\n"
            "*Remember: I am a wellness support tool, not a licensed therapist. "
            "For serious concerns, please reach out to a mental health professional.*\n\n"
            "How are you feeling today?"
        ),
        (
            "Hi there. Welcome — I am glad you are here. "
            "There is no pressure to say anything in particular. "
            "You can start wherever feels right. How are you doing?"
        ),
    ],

    # ── Help request ──────────────────────────────────────────────────────
    "help": [
        (
            "Of course — I am here to help. I can:\n"
            "- Listen without judgement\n"
            "- Help you process difficult emotions\n"
            "- Share coping techniques\n"
            "- Point you to professional resources\n\n"
            "What would be most helpful for you right now?"
        ),
    ],

    # ── General fallback ──────────────────────────────────────────────────
    "general": [
        (
            "Thank you for sharing that with me. I want to make sure "
            "I understand what you are going through. Could you tell me "
            "a little more about how you are feeling?"
        ),
        (
            "I am here and I am listening. Sometimes it is hard to find "
            "the right words — that is okay. Take your time."
        ),
        (
            "It sounds like something is weighing on you. "
            "You do not have to figure everything out at once. "
            "What feels most important to talk about right now?"
        ),
    ],
}

# Disclaimer appended to responses for serious mental health topics
_DISCLAIMER = (
    "\n\n---\n*I am a support tool, not a licensed therapist. "
    "If you are in distress, please speak to a mental health professional "
    "or contact a crisis helpline.*"
)

_SERIOUS_INTENTS = {
    "depression", "anxiety", "loneliness", "sleep", "relationships"
}


# ---------------------------------------------------------------------------
# ConversationContext
# ---------------------------------------------------------------------------

class ConversationContext:
    """
    Maintains a sliding window of conversation history and derives
    session-level signals for the ResponseEngine.

    Key signals produced:
        is_escalating()   — True when 3+ of the last 5 emotions are negative
        crisis_flagged    — True for the rest of the session once crisis detected
        get_recent_intents() — Last N user intents (detects repetition)
    """

    _NEGATIVE_EMOTIONS = {"sadness", "anxiety", "anger", "loneliness"}

    def __init__(self, max_history: int = 10):
        self.history:                List[Dict] = []
        self.max_history:            int        = max_history
        self.crisis_flagged:         bool       = False
        self.dominant_emotion_history: List[str] = []

    def add_turn(self, role: str, content: str, nlp_data: dict = None):
        """
        Append a conversation turn.

        Args:
            role:     "user" or "assistant"
            content:  message text
            nlp_data: merged NLP + emotion result dict (user turns only)
        """
        entry = {"role": role, "content": content}
        if nlp_data:
            entry["nlp_data"] = nlp_data
            emotion = nlp_data.get("emotion_result", {}).get("emotion")
            if emotion:
                self.dominant_emotion_history.append(emotion)

        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def get_recent_intents(self, n: int = 3) -> List[str]:
        """Return intents from the last N user turns."""
        user_turns = [h for h in self.history if h["role"] == "user"]
        return [
            t.get("nlp_data", {}).get("intent", "")
            for t in user_turns[-n:]
        ]

    def is_escalating(self) -> bool:
        """Return True when the last 5 emotions contain 3+ negative ones."""
        recent = self.dominant_emotion_history[-5:]
        if len(recent) < 2:
            return False
        return sum(1 for e in recent if e in self._NEGATIVE_EMOTIONS) >= 3

    def get_formatted_history(self) -> List[Dict]:
        """Return history as a simple list of {role, content} dicts."""
        return [{"role": h["role"], "content": h["content"]}
                for h in self.history]

    def reset(self):
        """Clear all state (used when user clicks Reset)."""
        self.history                  = []
        self.crisis_flagged           = False
        self.dominant_emotion_history = []


# ---------------------------------------------------------------------------
# ResponseEngine
# ---------------------------------------------------------------------------

class ResponseEngine:
    """
    Selects a response string given:
        nlp_result    — output of nlp.preprocessor.run_pipeline()
        emotion_result — output of ai.emotion_classifier.predict()
        context       — ConversationContext instance

    Decision order:
        1. Crisis intent          → helpline response
        2. Post-crisis compound   → safety check message
        3. Escalation             → escalation note appended
        4. Template lookup        → intent + sentiment match
        5. Fallback               → general empathetic prompt
    """

    def __init__(self):
        self._used: set = set()   # track recently used responses for variety

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _pick(self, options: list) -> str:
        """Choose from options, avoiding recently used ones."""
        unused = [r for r in options if r not in self._used]
        if not unused:
            self._used.clear()
            unused = options
        chosen = random.choice(unused)
        self._used.add(chosen)
        return chosen

    def _template(self, intent: str, sentiment: str) -> str:
        """Look up the best matching response template."""
        pool = RESPONSES.get(intent)

        if pool is None:
            return self._pick(RESPONSES["general"])

        if isinstance(pool, list):          # flat list (crisis / positive / greeting / help / general)
            return self._pick(pool)

        if isinstance(pool, dict):          # nested by sentiment
            options = (pool.get(sentiment)
                       or pool.get("negative")
                       or list(pool.values())[0])
            return self._pick(options)

        return self._pick(RESPONSES["general"])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        nlp_result:    dict,
        emotion_result: dict,
        context:       ConversationContext,
    ) -> str:
        """
        Generate and return a response string.

        Args:
            nlp_result:    {'intent', 'sentiment': {'label', 'compound'}, ...}
            emotion_result: {'emotion', 'confidence', ...}
            context:       live ConversationContext

        Returns:
            A formatted string ready to display in the UI.
        """
        intent    = nlp_result.get("intent", "general")
        sentiment = nlp_result.get("sentiment", {}).get("label", "neutral")
        compound  = nlp_result.get("sentiment", {}).get("compound", 0.0)

        # ── Priority 1: Crisis ────────────────────────────────────────
        if intent == "crisis":
            context.crisis_flagged = True
            return self._pick(RESPONSES["crisis"])

        # ── Priority 2: Post-crisis safety check ──────────────────────
        if context.crisis_flagged and compound < -0.3:
            return (
                "I am still here with you. Please remember — "
                "talking to someone trained to help can make a real difference. "
                "Are you safe right now?"
            )

        # ── Priority 3: Escalation note ───────────────────────────────
        escalation_note = ""
        if context.is_escalating():
            escalation_note = (
                "\n\n*I notice you have been sharing some difficult feelings "
                "throughout our conversation. A trained therapist can offer "
                "deeper support than I can — it might be worth reaching out to one.*"
            )

        # ── Priority 4: Template response ─────────────────────────────
        response = self._template(intent, sentiment)

        # ── Context continuity acknowledgement ────────────────────────
        recent = context.get_recent_intents()
        if len(set(recent)) == 1 and recent[0] == intent and len(recent) >= 2:
            response = "I can see this is really on your mind. " + response

        # ── Append disclaimer for serious topics ──────────────────────
        if intent in _SERIOUS_INTENTS or compound < -0.4:
            response += _DISCLAIMER

        return response + escalation_note


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_engine_instance: ResponseEngine = None


def get_engine() -> ResponseEngine:
    """Return the shared ResponseEngine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = ResponseEngine()
    return _engine_instance
