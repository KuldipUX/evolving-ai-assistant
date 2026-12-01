from openai import OpenAI

from config import OLLAMA_API_KEY, OLLAMA_BASE_URL, OLLAMA_MODEL

client = OpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key=OLLAMA_API_KEY,
)


def stream_chat_completion(messages, tools):
    content_parts = []
    tool_calls = {}

    with client.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        stream=True,
    ) as stream:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            if delta.content:
                content_parts.append(delta.content)
                print(delta.content, end="", flush=True)

            for tool_delta in delta.tool_calls or []:
                tool_call = tool_calls.setdefault(
                    tool_delta.index,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tool_delta.id:
                    tool_call["id"] = tool_delta.id

                if tool_delta.function:
                    if tool_delta.function.name:
                        tool_call["function"]["name"] += tool_delta.function.name
                    if tool_delta.function.arguments:
                        tool_call["function"]["arguments"] += (
                            tool_delta.function.arguments
                        )

    completed_tool_calls = [
        tool_calls[index] for index in sorted(tool_calls)
    ]
    return "".join(content_parts), completed_tool_calls
