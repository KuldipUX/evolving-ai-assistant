# python simple_ai_assistant.py 
import json
from utilites import log
from config import OLLAMA_BASE_URL, OLLAMA_MODEL
from llm import stream_chat_completion
from tools import FUNCTION_NAME_TO_MAP, TOOLS


# Assistant instructions
SYSTEM_PROMPT = """
You are a friendly and helpful AI assistant.

Instructions:
1. Answer in a clear, simple and beginner-friendly way.
2. Maintain conversation context.
3. Use available tools whenever required.
4. If the user asks for weather and/or time in their current location,
   use get_local_weather_and_time. This tool gets the location first,
   then the weather, then the local time.
5. If the user asks for their current city or location only, use
   get_current_location.
6. If the user asks for weather in a specified city, use get_city_weather.
7. If the user asks for the current date or time without a location, use
   get_current_time.
8. Never claim that you used a tool unless it was actually executed.
9. Do not say that you cannot access weather information
   when the weather tool is available.
10. Keep answers concise and natural.
"""


# Conversation history
messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]


print("AI Assistant is ready!")
print("Type 'exit' to quit.\n")
log(f"Using model {OLLAMA_MODEL} at {OLLAMA_BASE_URL}")


while True:

    user_input = input("You: ").strip()

    # Exit condition
    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("\nAI: Goodbye! Have a great day.")
        break

    if not user_input:
        continue

    conversation_length = len(messages)

    # Add user message to conversation
    messages.append({
        "role": "user",
        "content": user_input
    })

    try:
        while True:
            print("\nAssistant: ", end="", flush=True)
            assistant_reply, tool_calls = stream_chat_completion(
                messages,
                TOOLS,
            )
            print()

            if not tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": assistant_reply
                })
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_reply or None,
                    "tool_calls": tool_calls,
                }
            )

            for tool_call in tool_calls:
                function_name = tool_call["function"]["name"]

                # Convert tool arguments from JSON to Python dictionary
                function_args = json.loads(
                    tool_call["function"]["arguments"] or "{}"
                )

                print(f"\nExecuting tool: {function_name}")
                print("Arguments:", function_args)

                # Find the corresponding Python function
                function_to_call = FUNCTION_NAME_TO_MAP.get(
                    function_name
                )

                if function_to_call is None:
                    result = f"Error: Unknown function {function_name}"

                else:
                    try:
                        result = function_to_call(**function_args)

                    except Exception as tool_error:
                        result = f"Tool execution error: {str(tool_error)}"

                print("Tool result:", result)

                # Send tool result back to the model
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, default=str)
                })

    except KeyboardInterrupt:
        del messages[conversation_length:]
        print("\n\n[Generation interrupted. Enter a new message to continue.]")
        continue

    except Exception as error:
        print("\nError:", error)
