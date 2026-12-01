import io
import runpy
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


class AssistantInterruptTests(unittest.TestCase):
    def test_interrupt_discards_current_turn_and_returns_to_prompt(self):
        script = Path(__file__).with_name("simple_ai_assistant.py")
        output = io.StringIO()

        with patch("builtins.input", side_effect=["cancel this", "exit"]):
            with patch("llm.stream_chat_completion", side_effect=KeyboardInterrupt):
                with redirect_stdout(output):
                    namespace = runpy.run_path(str(script))

        self.assertEqual(
            [message["role"] for message in namespace["messages"]],
            ["system"],
        )
        self.assertIn("Generation interrupted", output.getvalue())


if __name__ == "__main__":
    unittest.main()
