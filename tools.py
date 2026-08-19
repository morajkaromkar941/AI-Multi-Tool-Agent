"""
tools.py - Core and Extension Tools for AI Multi-Tool Agent.

Implements:
1. calculate: Safe mathematical expression evaluator using AST (no unrestricted eval).
2. get_weather: Real-time weather lookup via Open-Meteo API (no API key needed).
3. text_utility: Text analysis and transformations (word count, char count, case, reverse).
4. convert_units: Multi-domain unit conversions (length, mass, temperature).
"""

import ast
import operator
import re
from typing import Any, Dict, Optional, Union
import requests

# ==============================================================================
# TOOL 1: CALCULATOR (SAFE AST-BASED EVALUATION)
# ==============================================================================

# Supported binary operations
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

# Supported unary operations
SAFE_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_ast(node: ast.AST) -> Union[int, float]:
    """Recursively evaluates an AST node containing only safe math operations."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)

    # Constant numbers (int, float)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    # Unary operations (e.g. -5, +3)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type in SAFE_UNARY_OPERATORS:
            operand_val = _safe_eval_ast(node.operand)
            return SAFE_UNARY_OPERATORS[op_type](operand_val)
        raise ValueError(f"Unsupported unary operator: {op_type.__name__}")

    # Binary operations (e.g. 2 + 2, 5 * (3 - 1))
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type in SAFE_OPERATORS:
            left_val = _safe_eval_ast(node.left)
            right_val = _safe_eval_ast(node.right)

            # Security limit on exponentiation to prevent CPU freeze / Memory DoS
            if op_type is ast.Pow:
                if abs(right_val) > 1000:
                    raise ValueError("Exponent too large (maximum allowed exponent is 1000).")
                if abs(left_val) > 1000 and right_val > 100:
                    raise ValueError("Calculation would cause integer overflow.")

            # Zero division prevention
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right_val == 0:
                raise ZeroDivisionError("Division by zero is undefined.")

            return SAFE_OPERATORS[op_type](left_val, right_val)
        raise ValueError(f"Unsupported binary operator: {op_type.__name__}")

    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression without unrestricted eval().

    Args:
        expression: Mathematical string (e.g., '25 * 18', '(20 + 10) * 5', '2 ** 10').

    Returns:
        The evaluated result as a string or a descriptive error message.
    """
    if not expression or not expression.strip():
        return "Error: Empty expression provided."

    clean_expr = expression.strip()

    try:
        # Parse into Abstract Syntax Tree
        parsed = ast.parse(clean_expr, mode="eval")
        result = _safe_eval_ast(parsed)

        # Format integer results cleanly (e.g. 450.0 -> 450)
        if isinstance(result, float) and result.is_integer():
            result = int(result)

        return str(result)
    except ZeroDivisionError as e:
        return f"Error: {str(e)}"
    except (ValueError, SyntaxError) as e:
        return f"Error: Invalid math expression ({str(e)})."
    except OverflowError:
        return "Error: Calculation result exceeds maximum numerical limits."
    except Exception as e:
        return f"Error: Failed to evaluate expression ({str(e)})."


# ==============================================================================
# TOOL 2: WEATHER LOOKUP (OPEN-METEO API)
# ==============================================================================

# WMO Weather interpretation codes
WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def get_weather(city: str) -> str:
    """
    Look up current weather for a city using Open-Meteo free API (no key required).

    Args:
        city: Name of the city (e.g., 'Mumbai', 'London', 'New York').

    Returns:
        Formatted current weather details or a helpful error message.
    """
    if not city or not city.strip():
        return "Error: City name cannot be empty."

    clean_city = city.strip()

    try:
        # Step 1: Geocoding lookup to get latitude/longitude
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_params = {"name": clean_city, "count": 1, "language": "en", "format": "json"}
        geo_response = requests.get(geo_url, params=geo_params, timeout=10)

        if geo_response.status_code != 200:
            return f"Error: Geocoding service returned status code {geo_response.status_code}."

        geo_data = geo_response.json()
        results = geo_data.get("results")

        if not results or len(results) == 0:
            return f"Error: Could not find location for city '{clean_city}'. Please verify the spelling."

        location = results[0]
        latitude = location.get("latitude")
        longitude = location.get("longitude")
        resolved_name = location.get("name", clean_city)
        country = location.get("country", "")
        admin1 = location.get("admin1", "")

        loc_label = f"{resolved_name}"
        if admin1 and admin1 != resolved_name:
            loc_label += f", {admin1}"
        if country:
            loc_label += f", {country}"

        # Step 2: Fetch current weather
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,wind_speed_10m,weather_code",
            "timezone": "auto",
        }
        weather_resp = requests.get(weather_url, params=weather_params, timeout=10)

        if weather_resp.status_code != 200:
            return f"Error: Weather service returned status code {weather_resp.status_code}."

        weather_data = weather_resp.json()
        current = weather_data.get("current", {})

        temp_c = current.get("temperature_2m", "N/A")
        apparent_temp_c = current.get("apparent_temperature", "N/A")
        humidity = current.get("relative_humidity_2m", "N/A")
        wind_speed = current.get("wind_speed_10m", "N/A")
        wmo_code = current.get("weather_code", 0)

        condition = WMO_WEATHER_CODES.get(wmo_code, "Unknown condition")

        return (
            f"Weather for {loc_label}:\n"
            f"- Condition: {condition}\n"
            f"- Temperature: {temp_c}°C (Feels like: {apparent_temp_c}°C)\n"
            f"- Humidity: {humidity}%\n"
            f"- Wind Speed: {wind_speed} km/h"
        )

    except requests.exceptions.Timeout:
        return "Error: Weather request timed out. Please check your internet connection."
    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to the weather service (network connection error)."
    except requests.exceptions.RequestException as e:
        return f"Error: Network issue while fetching weather ({str(e)})."
    except Exception as e:
        return f"Error: Unexpected failure while fetching weather ({str(e)})."


# ==============================================================================
# TOOL 3: WORD/TEXT UTILITY
# ==============================================================================

def text_utility(operation: str, text: str) -> str:
    """
    Perform text transformations and statistical analysis.

    Args:
        operation: The operation to perform ('count_words', 'count_characters',
                   'uppercase', 'lowercase', 'reverse').
        text: The target text to process.

    Returns:
        Result of the text operation or error description.
    """
    if text is None:
        return "Error: Input text is None."

    if not operation or not operation.strip():
        return "Error: Operation name must be specified."

    op = operation.strip().lower()

    if op in ("count_words", "word_count", "words"):
        words = text.split()
        return f"Word count: {len(words)}"

    if op in ("count_characters", "char_count", "characters", "length"):
        total_chars = len(text)
        no_spaces = len(text.replace(" ", "").replace("\t", "").replace("\n", ""))
        return f"Character count: {total_chars} (excluding whitespace: {no_spaces})"

    if op in ("uppercase", "upper", "to_upper"):
        return text.upper()

    if op in ("lowercase", "lower", "to_lower"):
        return text.lower()

    if op in ("reverse", "reversed", "invert"):
        return text[::-1]

    return (
        f"Error: Unknown text operation '{operation}'. "
        f"Supported operations: count_words, count_characters, uppercase, lowercase, reverse."
    )


# ==============================================================================
# TOOL 4: UNIT CONVERTER
# ==============================================================================

# Length conversion factors to meters (m)
LENGTH_TO_METERS = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
    "mi": 1609.344,
    "mile": 1609.344,
    "miles": 1609.344,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "in": 0.0254,
    "inch": 0.0254,
    "inches": 0.0254,
    "yd": 0.9144,
    "yard": 0.9144,
    "yards": 0.9144,
}

# Mass conversion factors to kilograms (kg)
MASS_TO_KG = {
    "kg": 1.0,
    "kilogram": 1.0,
    "kilograms": 1.0,
    "g": 0.001,
    "gram": 0.001,
    "grams": 0.001,
    "mg": 0.000001,
    "milligram": 0.000001,
    "milligrams": 0.000001,
    "lb": 0.45359237,
    "lbs": 0.45359237,
    "pound": 0.45359237,
    "pounds": 0.45359237,
    "oz": 0.028349523125,
    "ounce": 0.028349523125,
    "ounces": 0.028349523125,
}

# Temperature units
TEMP_UNITS = {
    "c": "celsius",
    "celsius": "celsius",
    "f": "fahrenheit",
    "fahrenheit": "fahrenheit",
    "k": "kelvin",
    "kelvin": "kelvin",
}


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """
    Convert a numerical value between compatible units (Length, Mass, Temperature).

    Args:
        value: The numerical quantity to convert.
        from_unit: The source unit (e.g. 'km', 'kg', 'celsius', 'meters', 'lbs').
        to_unit: The target unit (e.g. 'miles', 'pounds', 'fahrenheit', 'feet').

    Returns:
        Formatted conversion result or an error message.
    """
    try:
        val = float(value)
    except (ValueError, TypeError):
        return f"Error: Invalid numerical value '{value}'."

    u_from = from_unit.strip().lower()
    u_to = to_unit.strip().lower()

    # Temperature Conversion
    if u_from in TEMP_UNITS and u_to in TEMP_UNITS:
        from_temp = TEMP_UNITS[u_from]
        to_temp = TEMP_UNITS[u_to]

        # Convert to Celsius first
        if from_temp == "celsius":
            celsius = val
        elif from_temp == "fahrenheit":
            celsius = (val - 32) * 5 / 9
        elif from_temp == "kelvin":
            celsius = val - 273.15
        else:
            return f"Error: Unsupported temperature unit '{from_unit}'."

        # Convert Celsius to Target
        if to_temp == "celsius":
            res = celsius
        elif to_temp == "fahrenheit":
            res = (celsius * 9 / 5) + 32
        elif to_temp == "kelvin":
            res = celsius + 273.15
        else:
            return f"Error: Unsupported temperature unit '{to_unit}'."

        return f"{val:g} {from_unit} = {res:.2f} {to_unit}"

    # Length Conversion
    if u_from in LENGTH_TO_METERS and u_to in LENGTH_TO_METERS:
        meters = val * LENGTH_TO_METERS[u_from]
        res = meters / LENGTH_TO_METERS[u_to]
        return f"{val:g} {from_unit} = {res:.4g} {to_unit}"

    # Mass / Weight Conversion
    if u_from in MASS_TO_KG and u_to in MASS_TO_KG:
        kg = val * MASS_TO_KG[u_from]
        res = kg / MASS_TO_KG[u_to]
        return f"{val:g} {from_unit} = {res:.4g} {to_unit}"

    # Incompatible or Unknown Units
    return (
        f"Error: Cannot convert from '{from_unit}' to '{to_unit}'. "
        f"Ensure both units belong to the same dimension (Length, Mass, or Temperature)."
    )


# ==============================================================================
# TOOL REGISTRY & METADATA
# ==============================================================================

AVAILABLE_TOOLS_MAP = {
    "calculate": calculate,
    "get_weather": get_weather,
    "text_utility": text_utility,
    "convert_units": convert_units,
}

TOOL_DISPLAY_NAMES = {
    "calculate": "Calculator",
    "get_weather": "Weather Lookup",
    "text_utility": "Text Utility",
    "convert_units": "Unit Converter",
}


def execute_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """
    Executes a registered tool by name with arguments and returns the string output.
    """
    if tool_name not in AVAILABLE_TOOLS_MAP:
        return f"Error: Tool '{tool_name}' is not registered."

    func = AVAILABLE_TOOLS_MAP[tool_name]
    try:
        return func(**arguments)
    except Exception as e:
        return f"Error executing tool '{tool_name}': {str(e)}"
