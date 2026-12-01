from llm import stream_chat_completion
from tools import TOOLS


if __name__ == "__main__":
    messages = [
        {
            "role": "system",
            "content": "You are a friendly and helpful AI assistant.",
        },
        {"role": "user", "content": "Hello, how are you?"},
    ]

    print("Assistant: ", end="", flush=True)
    stream_chat_completion(messages, tools=TOOLS)
    print()