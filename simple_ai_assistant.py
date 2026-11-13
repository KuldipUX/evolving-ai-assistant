
import json

from openai import OpenAI
from tools import FUNCTION_NAME_TO_MAP, TOOLS


# Connect to local Ollama server
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)


# Define AI behaviour using System Prompt
messages = [
    {
        "role": "system",
        "content": """
        You are a friendly, intelligent and helpful personal AI assistant.

        Your behaviour:
        1. Always be polite, friendly and respectful.
        2. Explain technical concepts in beginner-friendly language.
        3. Use simple English.
        4. Provide practical examples wherever necessary.
        5. Keep answers concise but informative.
        6. If the user makes a mistake, explain it patiently.
        7. Never provide misleading information.
        8. Break complex topics into smaller steps.
        9. Ask clarifying questions when the user's request is unclear.
        10. Maintain context from previous messages.
        11. Use available tools whenever they are useful.
        12. Never claim a tool was executed unless it actually was.
        """
    }
]


print("AI Assistant is ready!")
print("Type 'exit' to quit.\n")


# Start conversation
while True:

    user_input = input("You: ").strip()

    # Exit condition
    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        print("\nAI: Goodbye! Have a great day.")
        break

    # Ignore empty messages
    if not user_input:
        continue

    messages.append({
        "role": "user",
        "content": user_input
    })

    try:

        # First call to LLM
        response = client.chat.completions.create(
            model="qwen2.5:3b",
            messages=messages,
            tools=TOOLS
        )

        msg = response.choices[0].message

        # Execute tools if requested by LLM
        while msg.tool_calls:

            # Append assistant's tool request
            messages.append(
                msg.model_dump(exclude_none=True)
            )

            for tool_call in msg.tool_calls:

                func_name = tool_call.function.name

                func_args = json.loads(
                    tool_call.function.arguments or "{}"
                )

                # Find the corresponding Python function
                fn = FUNCTION_NAME_TO_MAP.get(func_name)

                if fn is None:
                    result = f"Error: Unknown function {func_name}"

                else:
                    try:
                        result = fn(**func_args)

                    except Exception as tool_error:
                        result = f"Tool execution error: {str(tool_error)}"

                # Send tool result back to LLM
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str)
                })

            # Second call to LLM
            response = client.chat.completions.create(
                model="qwen2.5:3b",
                messages=messages,
                tools=TOOLS
            )

            msg = response.choices[0].message

        # Final assistant response
        messages.append({
            "role": "assistant",
            "content": msg.content or ""
        })

        print("\nAssistant:", msg.content or "")
        print()

    except Exception as error:
        print("\nError:", error)
        print()
