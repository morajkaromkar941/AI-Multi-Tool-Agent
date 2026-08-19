"""
agent.py - AI Multi-Tool Agent powered by Google Gemini and Function Calling.

Orchestrates tool selection, execution, and synthesis using Google Gemini API.
"""

import os
import json
from typing import Callable, Optional, Dict, Any, List
from dotenv import load_dotenv

# Import tools and registry
import tools

# Load environment variables from .env file
load_dotenv()

# Fallback models in priority order if the configured model is unavailable
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]


class MultiToolAgent:
    """
    AI Agent that leverages Gemini Function Calling to autonomously choose and
    execute the appropriate tool before synthesizing a natural-language response.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        on_tool_selected: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
        on_tool_executing: Optional[Callable[[str], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
    ):
        """
        Initialize the MultiToolAgent.

        Args:
            api_key: Optional Gemini API key (falls back to GEMINI_API_KEY in .env).
            model_name: Optional Gemini model name (default from .env or gemini-2.5-flash).
            on_tool_selected: Callback when a tool is chosen by the LLM.
            on_tool_executing: Callback when execution starts.
            on_tool_result: Callback when the tool execution finishes.
        """
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.model_name = model_name or env_model or "gemini-2.5-flash"

        # Demonstration callbacks for visibility in CLI
        self.on_tool_selected = on_tool_selected
        self.on_tool_executing = on_tool_executing
        self.on_tool_result = on_tool_result

        # System prompt setting clear instructions for agent behavior
        self.system_instruction = (
            "You are AI Multi-Tool Agent, a helpful, precise, and polite AI assistant.\n"
            "You have access to 4 specialized tools:\n"
            "1. calculate: Evaluates mathematical and arithmetic expressions safely.\n"
            "2. get_weather: Retrieves real-time weather information for any city.\n"
            "3. text_utility: Performs word/character counts, uppercase, lowercase, or string reversal.\n"
            "4. convert_units: Converts measurements across Length, Mass, and Temperature.\n\n"
            "When the user's request requires calculations, weather data, text processing, or unit conversion, "
            "you MUST call the appropriate tool. Once the tool returns the result, synthesize a clear, "
            "direct, and friendly natural-language response for the user based on the tool's result.\n"
            "If the user is just greeting you or asking a general question not requiring tools, respond politely directly."
        )

        self._client = None
        self._init_client()

    def _init_client(self):
        """Initializes the google-genai Client if the API key is present."""
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            return

        try:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        except ImportError:
            self._client = None

    def is_configured(self) -> bool:
        """Returns True if a valid Gemini API key is configured."""
        return bool(self.api_key and self.api_key != "your_gemini_api_key_here")

    def _get_gemini_tools(self):
        """Constructs explicit Gemini Tool declarations using types.Schema."""
        from google.genai import types

        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="calculate",
                        description="Safely evaluates arithmetic and mathematical expressions (+, -, *, /, **, %, //, parentheses). Use this for any calculation, math question, or arithmetic.",
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={
                                "expression": types.Schema(
                                    type="STRING",
                                    description="The math expression to evaluate, e.g. '25 * 18', '(100 + 20) / 4', '2 ** 10'.",
                                )
                            },
                            required=["expression"],
                        ),
                    ),
                    types.FunctionDeclaration(
                        name="get_weather",
                        description="Fetches current real-time weather information (temperature, humidity, wind speed, condition) for any city in the world using Open-Meteo.",
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={
                                "city": types.Schema(
                                    type="STRING",
                                    description="The city name to look up weather for, e.g., 'Mumbai', 'Tokyo', 'London', 'New York'.",
                                )
                            },
                            required=["city"],
                        ),
                    ),
                    types.FunctionDeclaration(
                        name="text_utility",
                        description="Performs text analysis and operations including word count, character count, uppercase, lowercase, and string reversal.",
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={
                                "operation": types.Schema(
                                    type="STRING",
                                    enum=["count_words", "count_characters", "uppercase", "lowercase", "reverse"],
                                    description="The text operation to perform.",
                                ),
                                "text": types.Schema(
                                    type="STRING",
                                    description="The target text or sentence to process.",
                                ),
                            },
                            required=["operation", "text"],
                        ),
                    ),
                    types.FunctionDeclaration(
                        name="convert_units",
                        description="Converts measurements between compatible units across Length (km, miles, m, ft, in, cm), Mass (kg, lbs, g, oz), and Temperature (celsius, fahrenheit, kelvin).",
                        parameters=types.Schema(
                            type="OBJECT",
                            properties={
                                "value": types.Schema(
                                    type="NUMBER",
                                    description="The numeric value to convert, e.g., 10, 25.5, 100.",
                                ),
                                "from_unit": types.Schema(
                                    type="STRING",
                                    description="Source unit, e.g., 'km', 'kilograms', 'celsius', 'fahrenheit', 'meters', 'lbs'.",
                                ),
                                "to_unit": types.Schema(
                                    type="STRING",
                                    description="Target unit, e.g., 'miles', 'pounds', 'fahrenheit', 'celsius', 'feet', 'kg'.",
                                ),
                            },
                            required=["value", "from_unit", "to_unit"],
                        ),
                    ),
                ]
            )
        ]

    def _execute_tool_with_callbacks(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Executes a tool and triggers demonstration callbacks."""
        display_name = tools.TOOL_DISPLAY_NAMES.get(tool_name, tool_name.title())

        if self.on_tool_selected:
            self.on_tool_selected(tool_name, display_name, args)

        if self.on_tool_executing:
            self.on_tool_executing(tool_name)

        # Execute actual tool logic
        tool_output = tools.execute_tool(tool_name, args)

        if self.on_tool_result:
            self.on_tool_result(tool_name, tool_output)

        return tool_output

    def process_query(self, user_query: str) -> str:
        """
        Processes a natural-language query through Gemini tool-calling pipeline.

        Args:
            user_query: The natural-language string from the user.

        Returns:
            The final natural-language response.
        """
        if not user_query or not user_query.strip():
            return "Please provide a query or question."

        clean_query = user_query.strip()

        # Check API key configuration
        if not self.is_configured():
            return (
                "⚠️ GEMINI_API_KEY is not set or is using the default placeholder.\n"
                "Please add your Gemini API key to the .env file:\n\n"
                "  1. Open .env\n"
                "  2. Set GEMINI_API_KEY=your_actual_key_here\n"
                "  3. You can get a free API key at: https://aistudio.google.com/"
            )

        # Models to try (starting with the user's preferred model, then fallbacks)
        candidate_models = [self.model_name]
        for m in FALLBACK_MODELS:
            if m not in candidate_models:
                candidate_models.append(m)

        last_error = None

        for model_to_try in candidate_models:
            try:
                from google import genai
                from google.genai import types

                if not self._client:
                    self._client = genai.Client(api_key=self.api_key)

                gemini_tools = self._get_gemini_tools()

                # Configure model request with explicit function declarations
                config = types.GenerateContentConfig(
                    tools=gemini_tools,
                    system_instruction=self.system_instruction,
                    temperature=0.2,
                )

                contents = [
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=clean_query)],
                    )
                ]

                response = self._client.models.generate_content(
                    model=model_to_try,
                    contents=contents,
                    config=config,
                )

                # Update active model on success
                self.model_name = model_to_try

                # Check if Gemini decided to invoke any function
                function_calls = []
                if hasattr(response, "function_calls") and response.function_calls:
                    function_calls = list(response.function_calls)
                elif response.candidates and response.candidates[0].content:
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, "function_call") and part.function_call:
                            function_calls.append(part.function_call)

                # If no function call was made, return direct text response
                if not function_calls:
                    return response.text or "I processed your request."

                # Execute function call(s) requested by the model
                function_response_parts = []
                for fc in function_calls:
                    tool_name = fc.name
                    tool_args = dict(fc.args) if fc.args else {}

                    # Execute with visual callback
                    tool_result_str = self._execute_tool_with_callbacks(tool_name, tool_args)

                    function_response_parts.append(
                        types.Part.from_function_response(
                            name=tool_name,
                            response={"result": tool_result_str},
                        )
                    )

                # Send the tool execution result back to Gemini for natural-language synthesis
                follow_up_contents = [
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=clean_query)],
                    ),
                    response.candidates[0].content,
                    types.Content(
                        role="user",
                        parts=function_response_parts,
                    ),
                ]

                follow_up_response = self._client.models.generate_content(
                    model=model_to_try,
                    contents=follow_up_contents,
                    config=config,
                )

                return follow_up_response.text or "Completed tool execution successfully."

            except Exception as e:
                err_str = str(e)
                last_error = e

                # If 404 NOT_FOUND (model deprecated or unavailable), try next model in candidate_models
                if "404" in err_str or "NOT_FOUND" in err_str or "no longer available" in err_str:
                    continue

                if "API_KEY_INVALID" in err_str or "API key not valid" in err_str:
                    return "❌ Error: The provided GEMINI_API_KEY is invalid. Please check your key in .env."
                if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                    return "⚠️ Error: API rate limit exceeded or quota exhausted. Please try again in a moment."

                return f"❌ Error communicating with AI Agent: {err_str}"

        # If all candidates failed with 404
        return f"❌ Error communicating with AI Agent: {str(last_error)}"
