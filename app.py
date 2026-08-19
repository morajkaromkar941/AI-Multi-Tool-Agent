"""
app.py - Streamlit Web Interface for AI Multi-Tool Agent.

Run with:
    streamlit run app.py
"""

import os
import json
import streamlit as st
from dotenv import load_dotenv

import tools
from agent import MultiToolAgent

# Page configuration
st.set_page_config(
    page_title="AI Multi-Tool Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load environment variables
load_dotenv()

# Custom CSS for dark-glass aesthetic
st.markdown("""
<style>
    .stApp {
        background-color: #0b0f19;
    }
    .tool-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #38bdf8;
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("🤖 AI Multi-Tool Agent")
    st.caption("Autonomous Agent with Gemini Function Calling")

    st.markdown("---")
    st.subheader("🛠️ Available Tools")
    st.markdown("""
    - 🧮 **Calculator**: Safe AST arithmetic
    - 🌤️ **Weather**: Live Open-Meteo API
    - 🔤 **Text Utility**: Word/Char stats & transforms
    - 📏 **Unit Converter**: Length, mass, temperature
    """)

    st.markdown("---")
    st.subheader("💡 Sample Prompts")
    if st.button("🧮 25 * 18"):
        st.session_state.preset_prompt = "What is 25 * 18?"
    if st.button("🌤️ Weather in Mumbai"):
        st.session_state.preset_prompt = "What is the weather in Mumbai?"
    if st.button("📏 10 km to miles"):
        st.session_state.preset_prompt = "Convert 10 kilometers to miles."
    if st.button("🔤 Count words in AI sentence"):
        st.session_state.preset_prompt = "Count the words in: Artificial intelligence is powerful."

    st.markdown("---")
    st.caption("Built for AI Hackathon 2026")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Main Header
st.title("🤖 AI Multi-Tool Agent")
st.markdown("Ask anything in plain English. The agent autonomously determines and executes the right specialized tool.")

# Display Chat Messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🤖"):
        if "tool_meta" in msg and msg["tool_meta"]:
            meta = msg["tool_meta"]
            with st.expander(f"🔧 Tool Executed: **{meta.get('display_name', 'Tool')}** (`{meta.get('tool_name')}`)", expanded=True):
                st.markdown(f"**Arguments:** `{json.dumps(meta.get('args'))}`")
                st.code(meta.get("result", ""), language="text")
        st.markdown(msg["content"])

# User Input
prompt = st.chat_input("Ask a math, weather, text, or unit conversion question...")

# Handle preset buttons from sidebar
if "preset_prompt" in st.session_state and st.session_state.preset_prompt:
    prompt = st.session_state.preset_prompt
    st.session_state.preset_prompt = None

if prompt:
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # 2. Execute with Agent
    tool_meta = {}

    def on_tool_selected(tool_name, display_name, args):
        tool_meta["tool_name"] = tool_name
        tool_meta["display_name"] = display_name
        tool_meta["args"] = args

    def on_tool_result(tool_name, result):
        tool_meta["result"] = result

    agent = MultiToolAgent(
        on_tool_selected=on_tool_selected,
        on_tool_result=on_tool_result,
    )

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Reasoning & executing tools..."):
            response_text = agent.process_query(prompt)

            if tool_meta:
                with st.expander(f"🔧 Tool Executed: **{tool_meta.get('display_name', 'Tool')}** (`{tool_meta.get('tool_name')}`)", expanded=True):
                    st.markdown(f"**Arguments:** `{json.dumps(tool_meta.get('args'))}`")
                    st.code(tool_meta.get("result", ""), language="text")

            st.markdown(response_text)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "tool_meta": tool_meta if tool_meta else None
    })
