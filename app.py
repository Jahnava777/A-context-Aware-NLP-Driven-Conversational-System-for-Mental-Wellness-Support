"""
ui/app.py
=========
Streamlit Web Interface — MindEase Mental Wellness Chatbot

Run with:
    streamlit run ui/app.py

Layout:
    Left column  (75 %) — chat interface with message history and input
    Right column (25 %) — live NLP analysis sidebar + session analytics

Design choices:
    - Calm blue / green palette (psychologically calming)
    - Disclaimer always visible at the top
    - NLP sidebar shows what the AI "sees" — useful for viva demonstration
    - Session analytics track emotion journey across the conversation
"""

import sys
import os

# Ensure project root is on the Python path regardless of where streamlit
# is launched from.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

import streamlit as st
from chatbot import MentalWellnessBot

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MindEase — Mental Wellness Support",
    page_icon="💙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:wght@400;600&family=Inter:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: linear-gradient(135deg, #f0f4ff 0%, #e8f5e9 100%); }

.main-header { text-align:center; padding:1.2rem 0 0.4rem; }
.main-header h1 { font-family:'Lora',serif; color:#2c5f8a; font-size:2rem; margin-bottom:.2rem; }
.main-header p  { color:#5a7a9a; font-size:.9rem; }

.disclaimer-box {
    background:#fff8e1; border-left:4px solid #f9a825;
    border-radius:0 8px 8px 0; padding:.7rem 1rem;
    margin:.5rem 0 1rem; font-size:.83rem; color:#6d4c41;
}

.user-message {
    background:#2c5f8a; color:white;
    border-radius:18px 18px 4px 18px;
    padding:.65rem .95rem; margin:.35rem 0;
    max-width:76%; margin-left:auto; font-size:.92rem;
}
.bot-message {
    background:white; color:#2d3748;
    border-radius:18px 18px 18px 4px;
    padding:.65rem .95rem; margin:.35rem 0;
    max-width:82%;
    border:1px solid #e2e8f0;
    font-size:.92rem; line-height:1.6;
}

.stTextInput input {
    border-radius:25px !important;
    border:2px solid #bee3f8 !important;
    padding:.45rem 1rem !important; font-size:.92rem !important;
}
.stTextInput input:focus {
    border-color:#2c5f8a !important;
    box-shadow:0 0 0 3px rgba(44,95,138,.1) !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Emotion / sentiment colour maps for the sidebar
# ---------------------------------------------------------------------------

EMOTION_COLORS = {
    "sadness":    "#6b8cce",
    "anxiety":    "#e67e22",
    "anger":      "#e74c3c",
    "joy":        "#2ecc71",
    "loneliness": "#9b59b6",
    "neutral":    "#95a5a6",
}

SENTIMENT_COLORS = {
    "positive": "#27ae60",
    "negative": "#e74c3c",
    "neutral":  "#7f8c8d",
}

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def _init_session():
    if "bot" not in st.session_state:
        st.session_state.bot             = MentalWellnessBot()
        st.session_state.messages        = []   # list of {role, content}
        st.session_state.last_nlp        = {}
        st.session_state.session_started = False

_init_session()
bot: MentalWellnessBot = st.session_state.bot

# ---------------------------------------------------------------------------
# Layout — two columns
# ---------------------------------------------------------------------------

col_chat, col_side = st.columns([3, 1], gap="large")

# ===========================================================================
# LEFT: Chat panel
# ===========================================================================

with col_chat:

    st.markdown("""
    <div class="main-header">
        <h1>💙 MindEase</h1>
        <p>A safe space to share how you're feeling</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer-box">
        ⚠️ <strong>This is a support tool, not a replacement for professional therapy.</strong>
        If you are experiencing a crisis, please contact a licensed mental health
        professional or call a crisis helpline immediately.
    </div>""", unsafe_allow_html=True)

    # Opening message on first load
    if not st.session_state.session_started:
        welcome = bot.start_session()
        st.session_state.messages.append(
            {"role": "assistant", "content": welcome}
        )
        st.session_state.session_started = True

    # ── Render message history ───────────────────────────────────────────
    for msg in st.session_state.messages:
        html_content = msg["content"].replace("\n", "<br>")
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-message">🧑 {html_content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="bot-message">💙 {html_content}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Input form ───────────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input(
            label="message",
            placeholder="Share what's on your mind…",
            label_visibility="collapsed",
        )
        c_send, c_reset = st.columns([5, 1])
        with c_send:
            submitted = st.form_submit_button(
                "Send 💬", use_container_width=True
            )
        with c_reset:
            reset_clicked = st.form_submit_button("🔄 Reset")

    # ── Handle send ──────────────────────────────────────────────────────
    if submitted and user_input.strip():
        st.session_state.messages.append(
            {"role": "user", "content": user_input}
        )
        with st.spinner("…"):
            result = bot.respond(user_input)
        st.session_state.last_nlp = result
        st.session_state.messages.append(
            {"role": "assistant", "content": result["response"]}
        )
        st.rerun()

    # ── Handle reset ─────────────────────────────────────────────────────
    if reset_clicked:
        bot.reset()
        st.session_state.messages        = []
        st.session_state.last_nlp        = {}
        st.session_state.session_started = False
        st.rerun()

# ===========================================================================
# RIGHT: NLP Analysis sidebar
# ===========================================================================

with col_side:

    st.markdown("### 🔍 NLP Analysis")
    st.caption("Live insight after each message")

    nlp = st.session_state.get("last_nlp", {})

    if nlp:
        # Intent
        intent = nlp.get("intent", "—")
        st.markdown("**🎯 Intent**")
        st.markdown(
            f"<span style='background:#ebf8ff;color:#2b6cb0;"
            f"padding:3px 11px;border-radius:11px;font-size:.82rem;"
            f"font-weight:500'>{intent.upper()}</span>",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # Emotion
        st.markdown("**🧠 Emotion**")
        emotion = nlp.get("emotion", "neutral")
        conf    = nlp.get("confidence", 0.0)
        color   = EMOTION_COLORS.get(emotion, "#95a5a6")
        st.markdown(
            f"<span style='background:{color}22;color:{color};"
            f"padding:3px 11px;border-radius:11px;font-weight:600;"
            f"font-size:.88rem;border:1px solid {color}44'>"
            f"{emotion.upper()}</span>",
            unsafe_allow_html=True,
        )
        st.progress(conf, text=f"Confidence: {conf:.0%}")

        st.markdown("---")

        # Sentiment
        st.markdown("**💬 Sentiment**")
        sentiment = nlp.get("sentiment", "neutral")
        s_color   = SENTIMENT_COLORS.get(sentiment, "#7f8c8d")
        st.markdown(
            f"<span style='background:{s_color}22;color:{s_color};"
            f"padding:3px 11px;border-radius:11px;font-size:.82rem;"
            f"font-weight:500'>{sentiment.title()}</span>",
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # Key tokens
        st.markdown("**🔤 Key tokens**")
        tokens = nlp.get("tokens", [])
        st.caption(" · ".join(tokens[:8]) if tokens else "(none)")

    else:
        st.info("Analysis appears here after your first message.")

    st.markdown("---")

    # ── Session Analytics ────────────────────────────────────────────────
    st.markdown("### 📊 Analytics")
    analytics = bot.get_analytics()

    if analytics:
        st.metric("Turns", analytics.get("total_turns", 0))
        st.metric(
            "Dominant emotion",
            analytics.get("dominant_emotion", "—").title()
        )

        if analytics.get("crisis_flagged"):
            st.error("⚠️ Crisis detected — resources shown")
        elif analytics.get("is_escalating"):
            st.warning("📈 Distress appears to be escalating")
        else:
            st.success("✅ Conversation stable")

        # Emotion distribution mini-bars
        counts = analytics.get("emotion_counts", {})
        if counts:
            st.markdown("**Distribution**")
            max_c = max(counts.values())
            for em, c in sorted(counts.items(), key=lambda x: -x[1]):
                col_label, col_bar = st.columns([3, 1])
                filled = int((c / max_c) * 100)
                color  = EMOTION_COLORS.get(em, "#95a5a6")
                with col_label:
                    st.markdown(
                        f"<div style='background:#f7f7f7;border-radius:3px;"
                        f"overflow:hidden;height:14px;margin-bottom:2px'>"
                        f"<div style='background:{color};width:{filled}%;"
                        f"height:100%'></div></div>"
                        f"<small style='color:#666'>{em}</small>",
                        unsafe_allow_html=True,
                    )
                with col_bar:
                    st.markdown(
                        f"<small style='color:#888'>{c}</small>",
                        unsafe_allow_html=True,
                    )
    else:
        st.caption("Appears after a few messages.")

    st.markdown("---")
    st.markdown(
        "<p style='font-size:.7rem;color:#aaa;text-align:center'>"
        "MindEase v1.0 · Academic Project<br>"
        "Not a licensed mental health service</p>",
        unsafe_allow_html=True,
    )
