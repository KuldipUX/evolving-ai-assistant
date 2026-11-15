# python simple_ai_assistant.py 
import json
from openai import OpenAI
from tools import FUNCTION_NAME_TO_MAP, TOOLS


# Connect to Ollama
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)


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


while True:

    user_input = input("You: ").strip()

    # Exit condition
    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("\nAI: Goodbye! Have a great day.")
        break

    if not user_input:
        continue

    # Add user message to conversation
    messages.append({
        "role": "user",
        "content": user_input
    })

    try:

        # Get response from Ollama
        response = client.chat.completions.create(
            model="qwen2.5:3b",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        # Debugging: check whether the model selected a tool
        print("\nTOOL CALLS:", msg.tool_calls)

        # Execute tools if requested by the model
        while msg.tool_calls:

            # Save assistant tool-call message
            messages.append(
                msg.model_dump(exclude_none=True)
            )

            for tool_call in msg.tool_calls:

                function_name = tool_call.function.name

                # Convert tool arguments from JSON to Python dictionary
                function_args = json.loads(
                    tool_call.function.arguments or "{}"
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
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str)
                })

            # Ask the model to generate a response using tool results
            response = client.chat.completions.create(
                model="qwen2.5:3b",
                messages=messages,
                tools=TOOLS,
                tool_choice="auto"
            )

            msg = response.choices[0].message

        # Save and display final assistant response
        assistant_reply = msg.content or ""

        messages.append({
            "role": "assistant",
            "content": assistant_reply
        })

        print("\nAssistant:", assistant_reply)

    except Exception as error:
        print("\nError:", error)
