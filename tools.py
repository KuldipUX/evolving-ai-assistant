import json
import math
import os
from pathlib import Path
import requests
from datetime import datetime, timezone
from openai import OpenAI

from config import OLLAMA_API_KEY, OLLAMA_BASE_URL


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_FILE = Path(
    os.getenv("VECTOR_STORE_FILE", str(BASE_DIR / "vector_store.json"))
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
embedding_client = OpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key=OLLAMA_API_KEY,
)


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


# Tool 5: Search the vector store for relevant knowledge-base sections
def search_knowledge_base(query, top_k=3):
    if not query.strip():
        raise ValueError("The search query cannot be empty.")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if not VECTOR_STORE_FILE.is_file():
        raise FileNotFoundError(
            f"Vector store not found: {VECTOR_STORE_FILE}. "
            "Run Code Snippets/chunk_search.py to create it."
        )

    with VECTOR_STORE_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("The vector store does not contain any chunks.")

    response = embedding_client.embeddings.create(
        model=EMBED_MODEL,
        input=query,
    )
    query_vector = response.data[0].embedding
    query_norm = math.sqrt(sum(value * value for value in query_vector))

    results = []
    for chunk in chunks:
        chunk_vector = chunk["vector"]
        if len(query_vector) != len(chunk_vector):
            raise ValueError(
                "The query embedding and stored chunk embeddings have "
                "different dimensions."
            )

        chunk_norm = math.sqrt(sum(value * value for value in chunk_vector))
        if query_norm == 0 or chunk_norm == 0:
            score = 0.0
        else:
            dot_product = sum(
                query_value * chunk_value
                for query_value, chunk_value in zip(query_vector, chunk_vector)
            )
            score = dot_product / (query_norm * chunk_norm)

        results.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "score": float(score),
        })

    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:top_k]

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
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search the company knowledge base for relevant policy and process information. Use it to answer questions about company documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question about information in the company knowledge base."
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# Mapping tool names to Python functions
FUNCTION_NAME_TO_MAP = {
    "get_current_time": get_current_time,
    "get_current_location": get_current_location,
    "get_city_weather": get_city_weather,
    "get_local_weather_and_time": get_local_weather_and_time,
    "search_knowledge_base": search_knowledge_base,
}
