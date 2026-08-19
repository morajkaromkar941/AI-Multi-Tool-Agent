"""
tests/test_tools.py - Unit Test Suite for AI Multi-Tool Agent.

Tests all core and extension tools including:
- Calculator (safe AST evaluation, security boundaries, error cases)
- Weather lookup (mocked network responses, invalid locations, connection timeouts)
- Text utility (word count, character count, casing, reversal, invalid operations)
- Unit converter (length, mass, temperature, incompatible conversions, invalid inputs)
- Tool execution dispatcher
"""

import unittest
from unittest.mock import patch, MagicMock
import requests

import tools


class TestCalculatorTool(unittest.TestCase):
    """Test suite for the safe AST-based calculator tool."""

    def test_basic_arithmetic(self):
        self.assertEqual(tools.calculate("25 * 18"), "450")
        self.assertEqual(tools.calculate("100 / 4"), "25")
        self.assertEqual(tools.calculate("15 + 27"), "42")
        self.assertEqual(tools.calculate("100 - 37"), "63")
        self.assertEqual(tools.calculate("17 % 5"), "2")
        self.assertEqual(tools.calculate("17 // 5"), "3")

    def test_precedence_and_parentheses(self):
        self.assertEqual(tools.calculate("(20 + 10) * 5"), "150")
        self.assertEqual(tools.calculate("20 + 10 * 5"), "70")
        self.assertEqual(tools.calculate("((2 + 3) * (4 + 1)) / 5"), "5")

    def test_exponentiation(self):
        self.assertEqual(tools.calculate("2 ** 10"), "1024")
        self.assertEqual(tools.calculate("3 ** 3"), "27")

    def test_unary_operations(self):
        self.assertEqual(tools.calculate("-25 + 50"), "25")
        self.assertEqual(tools.calculate("+100 - (-50)"), "150")

    def test_division_by_zero(self):
        result = tools.calculate("10 / 0")
        self.assertIn("Division by zero", result)

        result_mod = tools.calculate("10 % 0")
        self.assertIn("Division by zero", result_mod)

    def test_invalid_syntax(self):
        result = tools.calculate("5 + * 2")
        self.assertIn("Error", result)

        result_empty = tools.calculate("")
        self.assertIn("Empty expression", result_empty)

    def test_security_disallowed_code_execution(self):
        """Verify that malicious/arbitrary code cannot be executed."""
        # Function calls
        res1 = tools.calculate("__import__('os').system('echo pwned')")
        self.assertIn("Error", res1)

        # Attribute access
        res2 = tools.calculate("(1).__class__")
        self.assertIn("Error", res2)

        # Builtin functions
        res3 = tools.calculate("eval('2+2')")
        self.assertIn("Error", res3)

        # Unknown variables
        res4 = tools.calculate("x + 5")
        self.assertIn("Error", res4)

    def test_exponent_dos_protection(self):
        """Verify that enormous exponents are rejected to prevent CPU DoS."""
        result = tools.calculate("2 ** 10000")
        self.assertIn("Exponent too large", result)


class TestTextUtilityTool(unittest.TestCase):
    """Test suite for the text utility tool."""

    def test_count_words(self):
        text = "Artificial intelligence is powerful."
        res = tools.text_utility("count_words", text)
        self.assertEqual(res, "Word count: 4")

        # Extra whitespace
        res_spaces = tools.text_utility("count_words", "  Hello   world  from   AI  ")
        self.assertEqual(res_spaces, "Word count: 4")

    def test_count_characters(self):
        text = "Hello World"
        res = tools.text_utility("count_characters", text)
        self.assertIn("Character count: 11", res)
        self.assertIn("excluding whitespace: 10", res)

    def test_uppercase_and_lowercase(self):
        self.assertEqual(tools.text_utility("uppercase", "hello world"), "HELLO WORLD")
        self.assertEqual(tools.text_utility("lowercase", "HELLO WORLD"), "hello world")

    def test_reverse(self):
        self.assertEqual(tools.text_utility("reverse", "hello"), "olleh")
        self.assertEqual(tools.text_utility("reverse", "racecar"), "racecar")

    def test_invalid_operation(self):
        res = tools.text_utility("unsupported_op", "some text")
        self.assertIn("Error: Unknown text operation", res)

    def test_empty_text_and_operation(self):
        self.assertEqual(tools.text_utility("", "hello"), "Error: Operation name must be specified.")
        self.assertEqual(tools.text_utility("count_words", None), "Error: Input text is None.")


class TestUnitConverterTool(unittest.TestCase):
    """Test suite for the multi-domain unit converter tool."""

    def test_length_conversion(self):
        # 10 km to miles
        res = tools.convert_units(10, "km", "miles")
        self.assertIn("10 km = 6.214 miles", res)

        # 1 mile to km
        res_m = tools.convert_units(1, "mile", "km")
        self.assertIn("1.609", res_m)

        # meters to feet
        res_ft = tools.convert_units(10, "meters", "feet")
        self.assertIn("32.81", res_ft)

    def test_mass_conversion(self):
        # 10 kg to pounds
        res = tools.convert_units(10, "kg", "pounds")
        self.assertIn("22.05", res)

        # 1 pound to grams
        res_g = tools.convert_units(1, "pound", "grams")
        self.assertIn("453.6", res_g)

    def test_temperature_conversion(self):
        # 100 F to C
        res_c = tools.convert_units(100, "fahrenheit", "celsius")
        self.assertEqual(res_c, "100 fahrenheit = 37.78 celsius")

        # 0 C to F
        res_f = tools.convert_units(0, "celsius", "fahrenheit")
        self.assertEqual(res_f, "0 celsius = 32.00 fahrenheit")

        # 0 C to Kelvin
        res_k = tools.convert_units(0, "celsius", "kelvin")
        self.assertEqual(res_k, "0 celsius = 273.15 kelvin")

    def test_incompatible_dimensions(self):
        res = tools.convert_units(10, "kilometers", "kilograms")
        self.assertIn("Cannot convert from 'kilometers' to 'kilograms'", res)

    def test_invalid_number_input(self):
        res = tools.convert_units("not_a_number", "km", "miles")
        self.assertIn("Invalid numerical value", res)


class TestWeatherTool(unittest.TestCase):
    """Test suite for the weather lookup tool with mocked HTTP requests."""

    def test_empty_city(self):
        self.assertEqual(tools.get_weather(""), "Error: City name cannot be empty.")
        self.assertEqual(tools.get_weather("   "), "Error: City name cannot be empty.")

    @patch("tools.requests.get")
    def test_successful_weather_lookup(self, mock_get):
        # Mock geocoding response
        mock_geo_resp = MagicMock()
        mock_geo_resp.status_code = 200
        mock_geo_resp.json.return_value = {
            "results": [
                {
                    "name": "Mumbai",
                    "latitude": 19.076,
                    "longitude": 72.8777,
                    "country": "India",
                    "admin1": "Maharashtra",
                }
            ]
        }

        # Mock weather forecast response
        mock_weather_resp = MagicMock()
        mock_weather_resp.status_code = 200
        mock_weather_resp.json.return_value = {
            "current": {
                "temperature_2m": 31.5,
                "apparent_temperature": 36.2,
                "relative_humidity_2m": 75,
                "wind_speed_10m": 14.8,
                "weather_code": 1,
            }
        }

        mock_get.side_effect = [mock_geo_resp, mock_weather_resp]

        result = tools.get_weather("Mumbai")
        self.assertIn("Weather for Mumbai, Maharashtra, India", result)
        self.assertIn("31.5°C", result)
        self.assertIn("Mainly clear", result)
        self.assertIn("75%", result)
        self.assertIn("14.8 km/h", result)

    @patch("tools.requests.get")
    def test_unknown_city(self, mock_get):
        mock_geo_resp = MagicMock()
        mock_geo_resp.status_code = 200
        mock_geo_resp.json.return_value = {"results": []}
        mock_get.return_value = mock_geo_resp

        result = tools.get_weather("NonExistentCityXYZ12345")
        self.assertIn("Could not find location for city", result)

    @patch("tools.requests.get")
    def test_network_timeout(self, mock_get):
        mock_get.side_effect = requests.exceptions.Timeout("Connection timed out")
        result = tools.get_weather("London")
        self.assertIn("Weather request timed out", result)

    @patch("tools.requests.get")
    def test_connection_error(self, mock_get):
        mock_get.side_effect = requests.exceptions.ConnectionError("Failed to connect")
        result = tools.get_weather("Tokyo")
        self.assertIn("network connection error", result)


class TestToolDispatcher(unittest.TestCase):
    """Test suite for execute_tool dispatcher."""

    def test_execute_tool_success(self):
        res = tools.execute_tool("calculate", {"expression": "50 * 2"})
        self.assertEqual(res, "100")

    def test_execute_tool_unregistered(self):
        res = tools.execute_tool("unknown_tool", {})
        self.assertIn("not registered", res)


if __name__ == "__main__":
    unittest.main()
