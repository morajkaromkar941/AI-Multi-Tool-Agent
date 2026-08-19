"""
main.py - CLI Interface for AI Multi-Tool Agent.

Provides an interactive command-line interface demonstrating Gemini function/tool calling
with real-time execution visibility for judges and users.
"""

import sys
import os
from typing import Any, Dict

# Ensure UTF-8 output encoding across Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from agent import MultiToolAgent


def print_banner():
    """Prints the application banner and available tools."""
    banner = """
============================================================
              🤖 AI MULTI-TOOL AGENT
============================================================

Available Tools:
  🧮 Calculator     - Safe mathematical expression evaluator
  🌤️ Weather        - Real-time weather lookup via Open-Meteo
  🔤 Text Utility   - Word count, character count, casing, reverse
  📏 Unit Converter - Length, mass, and temperature conversions

Commands:
  - Type your question in plain English.
  - Type 'help' to see sample queries.
  - Type 'exit' or 'quit' to exit.
============================================================
"""
    print(banner.strip())
    print()


def print_help():
    """Displays sample demonstration queries."""
    sample_queries = """
💡 Sample Demo Queries to Try:
------------------------------------------------------------
1. Math / Calculator:
   • "What is 25 * 18?"
   • "Calculate (150 + 50) / 4"
   • "What is 2 to the power of 10?"

2. Weather Lookup:
   • "What is the weather in Mumbai?"
   • "How is the weather in London right now?"
   • "What's the temperature and wind speed in Tokyo?"

3. Text Utility:
   • "Count the words in: Artificial intelligence is powerful."
   • "How many characters are in 'Google Gemini API'?"
   • "Convert this sentence to uppercase: hello hackathon world"
   • "Reverse the word python"

4. Unit Converter:
   • "Convert 10 kilometers to miles."
   • "How many pounds is 5 kilograms?"
   • "Convert 100 Fahrenheit to Celsius."
   • "Convert 50 meters to feet."
------------------------------------------------------------
"""
    print(sample_queries.strip())
    print()


def on_tool_selected(tool_name: str, display_name: str, args: Dict[str, Any]):
    """Callback when the AI agent autonomously selects a tool."""
    args_str = ", ".join(f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}" for k, v in args.items())
    print(f"\n🔧 Tool selected: {display_name} ({tool_name})")
    if args_str:
        print(f"📋 Arguments: {args_str}")


def on_tool_executing(tool_name: str):
    """Callback when tool execution begins."""
    print("⚙️ Executing...")


def on_tool_result(tool_name: str, result: str):
    """Callback when tool execution completes."""
    # Indent multiline outputs cleanly
    formatted_result = "\n   ".join(result.splitlines())
    print(f"✅ Tool result:\n   {formatted_result}\n")


def main():
    """Main CLI execution loop."""
    print_banner()

    # Initialize agent with visual callbacks
    agent = MultiToolAgent(
        on_tool_selected=on_tool_selected,
        on_tool_executing=on_tool_executing,
        on_tool_result=on_tool_result,
    )

    if not agent.is_configured():
        print("⚠️ NOTICE: GEMINI_API_KEY is not configured in .env file.")
        print("Please open .env and insert your free Gemini API key.")
        print("You can get a free key from: https://aistudio.google.com/\n")

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("\n👋 Goodbye! Thank you for using AI Multi-Tool Agent.\n")
                break

            if user_input.lower() in ("help", "?"):
                print_help()
                continue

            # Process query through the AI agent
            response = agent.process_query(user_input)

            print(f"🤖 Agent:\n{response}\n")
            print("-" * 60)

        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Session ended. Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ An unexpected error occurred: {str(e)}\n")


if __name__ == "__main__":
    main()
