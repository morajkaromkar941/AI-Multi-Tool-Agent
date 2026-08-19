"""
web_app.py - Modern Web UI Server for AI Multi-Tool Agent.

Provides a responsive REST API and web interface showcasing real-time tool execution,
interactive widgets, and conversational AI.
"""

import os
import sys
from typing import Dict, Any, Optional
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Ensure UTF-8 output encoding across Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from agent import MultiToolAgent
import tools

# Load environment
load_dotenv()

app = Flask(__name__, template_folder="templates")


@app.route("/")
def index():
    """Renders the modern web interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Processes a natural language query and captures real-time tool execution metadata.
    """
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Empty query provided", "response": "Please enter a query."}), 400

    # State to capture tool execution telemetry
    tool_event = {
        "tool_called": False,
        "tool_name": None,
        "tool_display_name": None,
        "tool_args": None,
        "tool_result": None,
    }

    def on_tool_selected(tool_name: str, display_name: str, args: Dict[str, Any]):
        tool_event["tool_called"] = True
        tool_event["tool_name"] = tool_name
        tool_event["tool_display_name"] = display_name
        tool_event["tool_args"] = args

    def on_tool_result(tool_name: str, result: str):
        tool_event["tool_result"] = result

    # Create agent instance
    agent = MultiToolAgent(
        on_tool_selected=on_tool_selected,
        on_tool_result=on_tool_result,
    )

    try:
        response_text = agent.process_query(query)
        return jsonify({
            "success": True,
            "response": response_text,
            "tool_called": tool_event["tool_called"],
            "tool_name": tool_event["tool_name"],
            "tool_display_name": tool_event["tool_display_name"],
            "tool_args": tool_event["tool_args"],
            "tool_result": tool_event["tool_result"],
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "response": f"An error occurred: {str(e)}",
            "tool_called": False,
        }), 500


@app.route("/api/config", methods=["POST"])
def config():
    """Updates API Key and model configuration in the environment and .env file."""
    data = request.get_json(silent=True) or {}
    api_key = data.get("api_key", "").strip()
    model = data.get("model", "gemini-2.5-flash").strip()

    if not api_key:
        return jsonify({"success": False, "error": "API Key cannot be empty."}), 400

    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GEMINI_MODEL"] = model

    # Persist to .env file
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    try:
        with open(env_path, "w", encoding="utf-8") as f:
            f.write(f"GEMINI_API_KEY={api_key}\nGEMINI_MODEL={model}\n")
    except Exception as e:
        print(f"Notice: Could not write to .env: {e}")

    return jsonify({"success": True, "model": model})


@app.route("/api/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "agent_configured": bool(os.getenv("GEMINI_API_KEY") and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here")
    })


def run_server():
    """Starts the Flask Web UI server."""
    port = int(os.getenv("PORT", 5000))
    print(f"\n" + "=" * 60)
    print(f"  🌐 AI MULTI-TOOL AGENT - MODERN WEB UI")
    print(f"=" * 60)
    print(f"\n  🚀 Server running at: http://127.0.0.1:{port}")
    print(f"  👉 Open your browser and navigate to: http://127.0.0.1:{port}\n")
    print(f"  Press Ctrl+C to stop the server.\n" + "=" * 60 + "\n")
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    run_server()
