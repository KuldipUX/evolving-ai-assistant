
import requests
from datetime import datetime, timezone


# Tool 1: Get current date and time
def get_current_time(utc_offset=None):
    current_time = datetime.now(timezone.utc)
    if utc_offset:
        offset = datetime.strptime(utc_offset, "%z").tzinfo
        current_time = current_time.astimezone(offset)
    else:
        current_time = current_time.astimezone()
    return current_time.strftime("%Y-%m-%d %H:%M:%S")


# Tool 2: Get the approximate current city from the public IP address
def get_current_location():
    response = requests.get("https://ipapi.co/json/", timeout=10)
    response.raise_for_status()
    data = response.json()

    city = data.get("city")
    utc_offset = data.get("utc_offset")
    if not city or not utc_offset:
        raise ValueError("The location service did not return a city and UTC offset.")

    return {
        "city": city,
        "region": data.get("region"),
        "country": data.get("country_name"),
        "timezone": data.get("timezone"),
        "utc_offset": utc_offset
    }


# Tool 3: Get current weather
def get_city_weather(city_name):
    url = f"https://wttr.in/{city_name}?format=3"

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    return response.text


# Tool 4: Chain location, weather, and local-time lookups in order
def get_local_weather_and_time():
    location = get_current_location()
    weather = get_city_weather(location["city"])
    local_time = get_current_time(location["utc_offset"])

    return {
        "city": location["city"],
        "region": location["region"],
        "country": location["country"],
        "timezone": location["timezone"],
        "weather": weather,
        "local_time": local_time
    }


# Tools available to the AI model
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Returns the current date and time, optionally for a UTC offset such as +0530.",
            "parameters": {
                "type": "object",
                "properties": {
                    "utc_offset": {
                        "type": "string",
                        "description": "Optional UTC offset in +HHMM or -HHMM format."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_location",
            "description": "Gets the approximate current city and timezone using IP-based geolocation. The public IP address is sent to ipapi.co.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Gets the current weather information for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city_name": {
                        "type": "string",
                        "description": "Name of the city, such as Agra or Delhi."
                    }
                },
                "required": ["city_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_local_weather_and_time",
            "description": "Gets weather and local time for the user's approximate current city. It looks up the city first, then fetches its weather, then its local time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    }
]


# Mapping tool names to Python functions
FUNCTION_NAME_TO_MAP = {
    "get_current_time": get_current_time,
    "get_current_location": get_current_location,
    "get_city_weather": get_city_weather,
    "get_local_weather_and_time": get_local_weather_and_time
}
