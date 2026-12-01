import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from llm import stream_chat_completion


def make_chunk(content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def __iter__(self):
        return iter(self.chunks)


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
        stream = FakeStream(chunks)
        output = io.StringIO()

        with patch(
            "llm.client.chat.completions.create",
            return_value=stream,
        ) as create:
            with redirect_stdout(output):
                content, tool_calls = stream_chat_completion([], tools=[])

        self.assertTrue(create.call_args.kwargs["stream"])
        self.assertTrue(stream.closed)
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

    def test_interrupt_closes_stream_and_propagates(self):
        class InterruptingStream(FakeStream):
            def __iter__(self):
                yield make_chunk("Partial response")
                raise KeyboardInterrupt

        stream = InterruptingStream([])
        with patch(
            "llm.client.chat.completions.create",
            return_value=stream,
        ):
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    stream_chat_completion([], tools=[])

        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
