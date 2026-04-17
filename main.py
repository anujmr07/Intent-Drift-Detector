import streamlit as st
import os
from dotenv import load_dotenv

from src.drift_detector import IntentDriftDetector
from src.rag_manager import RagManager
from src.generator import ResponseGenerator
from src.logger import SessionLogger

# Load .env variables (like GROQ_API_KEY)
load_dotenv()

st.set_page_config(page_title="Placement Intent Tracker", page_icon="🎓", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; }

    .intent-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .intent-interest    { background:#dbeafe; color:#1e40af; border:1px solid #93c5fd; }
    .intent-information { background:#e0e7ff; color:#3730a3; border:1px solid #a5b4fc; }
    .intent-comparison  { background:#f3e8ff; color:#6b21a8; border:1px solid #d8b4fe; }
    .intent-complaint   { background:#ffe4e6; color:#be123c; border:1px solid #fda4af; }
    .intent-decision    { background:#d1fae5; color:#065f46; border:1px solid #6ee7b7; }
    .intent-unknown     { background:#f3f4f6; color:#4b5563; border:1px solid #d1d5db; }

    .drift-alert {
        margin-top: 0.5rem;
        padding: 0.75rem;
        background:#fff1f2;
        border-left: 4px solid #f43f5e;
        border-radius: 4px;
        color: #881337;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def intent_css(intent_name: str) -> str:
    return f"intent-{intent_name.lower()}" if intent_name else "intent-unknown"


# ── Load Singletons ──────────────────────────────────────────────────────────

@st.cache_resource
def load_modules():
    detector = IntentDriftDetector()
    rag = RagManager()
    gen = ResponseGenerator()
    logger = SessionLogger()
    return detector, rag, gen, logger

try:
    detector, rag, gen, logger = load_modules()
except ValueError as e:
    st.error(f"Initialization Error: {str(e)}")
    st.stop()


# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🎓 Tracker Status")

    if st.button("Start New Session", type="primary"):
        detector.reset()
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("### Intent Legend")
    st.markdown("""
    <div style="display:flex; flex-direction:column; gap:0.5rem;">
        <span class="intent-badge intent-interest">INTEREST</span>
        <span class="intent-badge intent-information">INFORMATION</span>
        <span class="intent-badge intent-comparison">COMPARISON</span>
        <span class="intent-badge intent-complaint">COMPLAINT</span>
        <span class="intent-badge intent-decision">DECISION</span>
    </div>
    """, unsafe_allow_html=True)


# ── Main UI ───────────────────────────────────────────────────────────────────

st.markdown("## Student Placement Intent Journey Tracker")
st.caption("Monitoring intent evolution — from ambition to decision.")

# Render existing chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["content"])
            analysis = msg["analysis"]
            detected = analysis["detected_intent"]
            current  = analysis["current_intent"]

            if detected == "unknown" and current != "unknown":
                st.markdown('<span class="intent-badge intent-unknown">Intent: UNKNOWN</span>',
                            unsafe_allow_html=True)
                st.caption(f"Input unclear — continuing as **{current.upper()}**")
            else:
                st.markdown(f'<span class="intent-badge {intent_css(current)}">Intent: {current}</span>',
                            unsafe_allow_html=True)

            if analysis["intent_drift"]:
                prev = analysis["previous_intent"]
                curr = analysis["current_intent"]
                st.markdown(
                    f'<div class="drift-alert">🚨 <b>Drift Detected:</b> {prev.upper()} → {curr.upper()}</div>',
                    unsafe_allow_html=True
                )
        else:
            st.write(msg["content"])


# ── Chat input ────────────────────────────────────────────────────────────────

if prompt := st.chat_input("Type your message..."):
    # 1. Update existing Drift Detector 
    result = detector.update(prompt)
    current_intent = result["current_intent"]
    
    # 2. Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt, "analysis": result})
    
    # 3. Log if drift occurred
    if result["intent_drift"]:
         logger.log_drift(
             from_intent=result["previous_intent"],
             to_intent=result["current_intent"],
             trigger_message=prompt
         )
         
    # 4. Agent retrieves Context from ChromaDB
    retrieved_context = rag.search(query=prompt, intent_filter=current_intent)
    
    # 5. Agent generates response using Groq
    bot_response = gen.generate(
        user_message=prompt, 
        current_intent=current_intent, 
        rag_context=retrieved_context
    )
    
    # 6. Add assistant message to UI
    st.session_state.messages.append({"role": "assistant", "content": bot_response})
    
    # 7. Refresh
    st.rerun()

