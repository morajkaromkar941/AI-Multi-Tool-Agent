# 🤖 AI Multi-Tool Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Google Gemini API](https://img.shields.io/badge/AI-Google%20Gemini-orange.svg)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: Passing](https://img.shields.io/badge/Tests-26%2F26%20Passed-brightgreen.svg)]()

> An autonomous AI Multi-Tool Agent built with **Google Gemini Function Calling**, safe Python AST math evaluation, real-time Open-Meteo weather integration, text processing utilities, and multi-domain unit conversion.

---

## 📋 Table of Contents
- [1. Project Description](#1-project-description)
- [2. Problem Statement](#2-problem-statement)
- [3. Key Features](#3-key-features)
- [4. System Architecture](#4-system-architecture)
- [5. Tool Capabilities](#5-tool-capabilities)
- [6. Technologies Used](#6-technologies-used)
- [7. Installation & Setup](#7-installation--setup)
- [8. Environment Variables](#8-environment-variables)
- [9. How to Run](#9-how-to-run)
- [10. Example Queries](#10-example-queries)
- [11. Robust Error Handling](#11-robust-error-handling)
- [12. Running Tests](#12-running-tests)
- [13. 2-Minute Hackathon Demo Script](#13-2-minute-hackathon-demo-script)
- [14. Possible Judge Questions & Answers](#14-possible-judge-questions--answers)
- [15. Future Roadmap](#15-future-roadmap)

---

## 1. Project Description
**AI Multi-Tool Agent** is not just a standard chatbot. It is an agentic AI system that accepts natural-language user requests, understands the user's intent, autonomously selects the appropriate specialized tool via **native LLM tool/function calling**, executes the tool in a secure sandbox, receives the computed/retrieved data, and synthesizes a crystal-clear, conversational answer.

The application features **real-time visual tool execution feedback** in the CLI so judges and users can observe the exact cognitive decision-making step of the AI.

---

## 2. Problem Statement
Large Language Models (LLMs) suffer from well-known fundamental limitations:
1. **Mathematical Inaccuracy & Hallucination**: LLMs often hallucinate arithmetic results for large or nested calculations.
2. **Static Knowledge Cutoffs**: LLMs cannot provide current, real-time live data (like today's weather).
3. **String/Character Manipulation Deficits**: LLMs tokenize text in chunks, making exact character counts, word counts, and reversals unreliable.
4. **Unit Conversion Drift**: Multi-step unit conversions often suffer rounding errors or dimensional mismatches.

### The Solution:
By combining Google Gemini with **Function Calling** and deterministic specialized execution tools, our agent delegates heavy lifting to specialized routines while preserving natural language reasoning.

---

## 3. Key Features
- 🧠 **Autonomous Tool Selection**: Uses Google Gemini's native function calling schema instead of fragile regex or keyword matching.
- 🔒 **Secure AST Math Evaluation**: Safe arithmetic evaluation using Python's Abstract Syntax Tree parser (no unsafe `eval()`).
- 🌤️ **Live Global Weather**: Direct integration with Open-Meteo geocoding and forecast APIs (100% free, no API key required).
- 🔤 **Text Processing Utilities**: Exact word counting, character counting (with/without spaces), case conversions, and string reversal.
- 📏 **Multi-Domain Unit Converter**: Precise conversions across Length, Mass/Weight, and Temperature.
- 🖥️ **Interactive CLI with Visual Feedback**: Shows `🔧 Tool selected`, `⚙️ Executing...`, and `✅ Tool result` before generating the final response.
- 🛡️ **Graceful Edge-Case Handling**: Zero division protection, unknown city handling, network timeouts, and invalid unit warnings.
- 🧪 **Complete Unit Test Suite**: 26 automated unit tests covering all tools and error branches with 100% pass rate.

---

## 4. System Architecture

```
User Query (Natural Language)
          │
          ▼
┌──────────────────────────────┐
│  AI Multi-Tool Agent (LLM)   │
│   (Gemini Function Calling)  │
└──────────────┬───────────────┘
               │  Autonomous Tool Choice & Arguments
               ▼
┌────────────────────────────────────────────────────────┐
│                   Tool Registry                        │
│ ┌───────────────┐ ┌─────────────┐ ┌──────────────────┐ │
│ │  Calculator   │ │   Weather   │ │   Text Utility   │ │
│ │  (Safe AST)   │ │(Open-Meteo) │ │(Word/Char/Case)  │ │
│ └───────────────┘ └─────────────┘ └──────────────────┘ │
│ ┌────────────────────────────────────────────────────┐ │
│ │             Unit Converter (Length/Mass/Temp)      │ │
│ └────────────────────────────────────────────────────┘ │
└──────────────────────────────┬─────────────────────────┘
                               │ Structured Output
                               ▼
┌────────────────────────────────────────────────────────┐
│               Gemini Final Synthesis                   │
│         (Natural Language Conversational Answer)       │
└──────────────────────────────┬─────────────────────────┘
                               │
                               ▼
                    Interactive CLI Output
```

---

## 5. Tool Capabilities

### Tool 1 — Calculator (`calculate`)
- **Operations**: Addition (`+`), Subtraction (`-`), Multiplication (`*`), True Division (`/`), Floor Division (`//`), Modulo (`%`), Power (`**`), Parentheses `()`.
- **Security**: Built using Python's `ast` (Abstract Syntax Tree). Disallows function calls, attribute lookups, loops, and arbitrary code execution. Includes exponent size limits to prevent CPU DoS.

### Tool 2 — Weather Lookup (`get_weather`)
- **Provider**: Open-Meteo Geocoding & Weather Forecast API.
- **Data Returned**: Temperature (°C), Feels-like temperature (°C), WMO Weather condition description, Relative humidity (%), and Wind speed (km/h).
- **Error Handling**: Handles unknown cities, API downtime, and network timeouts.

### Tool 3 — Word & Text Utility (`text_utility`)
- **Supported Operations**:
  - `count_words`: Precise word count.
  - `count_characters`: Total characters and non-whitespace count.
  - `uppercase` / `lowercase`: Case transformations.
  - `reverse`: Exact string reversal.

### Tool 4 — Unit Converter (`convert_units`)
- **Length**: `km`, `miles`, `meters`, `feet`, `inches`, `centimeters`, `millimeters`, `yards`.
- **Mass / Weight**: `kg`, `pounds (lbs)`, `grams`, `ounces (oz)`, `milligrams`.
- **Temperature**: `Celsius`, `Fahrenheit`, `Kelvin`.
- **Validation**: Detects and rejects dimensional mismatches (e.g. converting `km` to `kg`).

---

## 6. Technologies Used
- **Language**: Python 3.10+
- **LLM Engine**: Google Gemini (`gemini-2.5-flash` / `gemini-3.7-flash`)
- **SDK**: `google-genai` (Official Google GenAI Python SDK)
- **HTTP Client**: `requests`
- **Configuration**: `python-dotenv`
- **Weather Service**: Open-Meteo Free REST API
- **Testing**: Python `unittest` & `unittest.mock`

---

## 7. Installation & Setup

### Prerequisites
- Python 3.10 or higher installed.
- A free Google Gemini API Key from [Google AI Studio](https://aistudio.google.com/).

### Step 1: Clone or Navigate to the Project
```bash
cd AI-Hackathon-Agent
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 8. Environment Variables

Open `.env` and add your Google Gemini API Key:
```env
GEMINI_API_KEY=AIzaSy...your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

---

## 9. How to Run

Launch the interactive CLI:
```bash
python main.py
```

---

## 10. Running Tests

Run the full automated test suite:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
