"""
chatbot.py
==========
Main Chatbot Orchestrator — MentalWellnessBot

Ties together every module:
    nlp.preprocessor      →  text understanding
    ai.emotion_classifier →  emotion prediction
    ai.response_engine    →  response selection + context

Data flow for each user message:

    raw text
        │
        ▼
    run_pipeline()          ← nlp/preprocessor.py
        │  {intent, sentiment, tokens, …}
        ▼
    classifier.predict()    ← ai/emotion_classifier.py
        │  {emotion, confidence, all_probs}
        ▼
    context.add_turn()      ← ai/response_engine.py  ConversationContext
        │  (updates history, emotion_history, crisis_flag)
        ▼
    engine.generate()       ← ai/response_engine.py  ResponseEngine
        │  applies priority rules, picks template
        ▼
    response string         → returned to UI / CLI

Usage (from Streamlit or CLI):
    from chatbot import MentalWellnessBot
    bot = MentalWellnessBot()
    print(bot.start_session())
    result = bot.respond("I feel really anxious today")
    print(result["response"])
"""

from nlp.preprocessor          import run_pipeline
from ai.emotion_classifier     import get_classifier
from ai.response_engine        import ResponseEngine, ConversationContext


class MentalWellnessBot:
    """
    Top-level chatbot class.

    Public methods:
        start_session() → str          Opening disclaimer message
        respond(text)   → dict         Process input, return result dict
        get_history()   → list         Formatted conversation history
        get_analytics() → dict         Session-level statistics
        reset()                        Clear context, start fresh
    """

    _OPENING_MESSAGE = (
        "**Important:** This chatbot is a mental wellness *support* tool and is "
        "**not a substitute for professional mental health care**. "
        "If you are in crisis, please contact a licensed therapist or call a "
        "crisis helpline immediately.\n\n"
        "With that said — I am here to listen. How are you feeling today?"
    )

    def __init__(self):
        self.classifier = get_classifier()
        self.engine     = ResponseEngine()
        self.context    = ConversationContext(max_history=10)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_session(self) -> str:
        """Return the opening disclaimer / welcome message."""
        return self._OPENING_MESSAGE

    def respond(self, user_input: str) -> dict:
        """
        Process a raw user message through the full pipeline.

        Args:
            user_input: Text as typed by the user.

        Returns a dict with:
            response    str    — bot reply to display
            intent      str    — detected intent (e.g. "anxiety")
            emotion     str    — classified emotion (e.g. "sadness")
            sentiment   str    — "positive" | "negative" | "neutral"
            confidence  float  — emotion classifier confidence (0–1)
            tokens      list   — meaningful tokens after preprocessing
        """
        if not user_input or not user_input.strip():
            return {
                "response":   "I am here whenever you are ready to share.",
                "intent":     "general",
                "emotion":    "neutral",
                "sentiment":  "neutral",
                "confidence": 0.0,
                "tokens":     [],
            }

        # Step 1 — NLP pipeline
        nlp_result = run_pipeline(user_input)

        # Step 2 — Emotion classification
        emotion_result = self.classifier.predict(user_input)

        # Step 3 — Update conversation context
        combined = {**nlp_result, "emotion_result": emotion_result}
        self.context.add_turn("user", user_input, combined)

        # Step 4 — Generate response
        response_text = self.engine.generate(
            nlp_result, emotion_result, self.context
        )

        # Step 5 — Store bot turn in context
        self.context.add_turn("assistant", response_text)

        return {
            "response":   response_text,
            "intent":     nlp_result["intent"],
            "emotion":    emotion_result["emotion"],
            "sentiment":  nlp_result["sentiment"]["label"],
            "confidence": emotion_result["confidence"],
            "tokens":     nlp_result["tokens"],
        }

    def get_history(self) -> list:
        """Return the formatted conversation history list."""
        return self.context.get_formatted_history()

    def get_analytics(self) -> dict:
        """
        Return session statistics for the UI analytics panel.

        Returns:
            {
                total_turns:     int
                emotion_counts:  dict  {emotion: count}
                dominant_emotion: str
                is_escalating:   bool
                crisis_flagged:  bool
            }
        """
        history = self.context.dominant_emotion_history
        if not history:
            return {}

        from collections import Counter
        counts   = Counter(history)
        dominant = counts.most_common(1)[0][0]

        return {
            "total_turns":      len(self.context.history) // 2,
            "emotion_counts":   dict(counts),
            "dominant_emotion": dominant,
            "is_escalating":    self.context.is_escalating(),
            "crisis_flagged":   self.context.crisis_flagged,
        }

    def reset(self):
        """Reset the conversation context (used by Reset button in UI)."""
        self.context.reset()


# ---------------------------------------------------------------------------
# Command-line interface (test without UI)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Mental Wellness Chatbot — CLI mode")
    print("  Type 'quit' to exit | 'reset' to start over")
    print("=" * 60)

    bot = MentalWellnessBot()
    print(f"\nBot: {bot.start_session()}\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Take care of yourself.")
            break

        if user_input.lower() == "quit":
            print("Bot: Take care of yourself.")
            break
        if user_input.lower() == "reset":
            bot.reset()
            print("Bot: Starting fresh. How are you feeling?")
            continue
        if not user_input:
            continue

        result = bot.respond(user_input)
        print(f"\nBot: {result['response']}")
        print(f"     [intent={result['intent']} | "
              f"emotion={result['emotion']} | "
              f"sentiment={result['sentiment']} | "
              f"confidence={result['confidence']:.0%}]\n")
