import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from llm import stream_chat_completion


def make_chunk(content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class StreamChatCompletionTests(unittest.TestCase):
    def test_streams_text_and_reassembles_fragmented_tool_calls(self):
        chunks = [
            make_chunk(
                "Checking ",
                [
                    SimpleNamespace(
                        index=0,
                        id="call_123",
                        function=SimpleNamespace(
                            name="get_current_", arguments='{"utc_'
                        ),
                    )
                ],
            ),
            make_chunk(
                "the time.",
                [
                    SimpleNamespace(
                        index=0,
                        id=None,
                        function=SimpleNamespace(
                            name="time",
                            arguments='offset":"+0530"}',
                        ),
                    )
                ],
            ),
        ]
        output = io.StringIO()

        with patch(
            "llm.client.chat.completions.create",
            return_value=chunks,
        ) as create:
            with redirect_stdout(output):
                content, tool_calls = stream_chat_completion([], tools=[])

        self.assertTrue(create.call_args.kwargs["stream"])
        self.assertEqual(content, "Checking the time.")
        self.assertEqual(output.getvalue(), "Checking the time.")
        self.assertEqual(
            tool_calls,
            [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_current_time",
                        "arguments": '{"utc_offset":"+0530"}',
                    },
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
