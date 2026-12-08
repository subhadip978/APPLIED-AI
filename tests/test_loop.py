import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.config import Config  # noqa: E402
from harness.loop import run_task  # noqa: E402
from harness.tools import Tools  # noqa: E402
from harness.transcript import Transcript  # noqa: E402


def make_config(root: Path, **overrides) -> Config:
    data = {
        "base_url": "http://localhost:1/v1",
        "model": "test-model",
        "api_key": "sk-test",
        "check_command": "exit 0",
    }
    data.update(overrides)
    config = Config(**data)
    config.config_path = root / "config.toml"
    return config


def tool_call(name: str, arguments: dict | str, call_id: str) -> dict:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}
        ],
    }


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []
        self.calls = 0

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        self.calls += 1
        return self.responses.pop(0)


class LoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = make_config(self.root)
        self.tools = Tools(self.root, self.config, "")
        self.transcript = Transcript(self.root / "run.jsonl")
        self.logs: list[str] = []

    def tearDown(self) -> None:
        self.transcript.close()
        self.tmp.cleanup()

    def run_loop(self, responses, config=None, tools=None):
        llm = FakeLLM(responses)
        outcome = run_task(
            "fix the thing",
            config or self.config,
            tools or self.tools,
            llm,
            self.transcript,
            out=self.logs.append,
        )
        return outcome, llm

    def test_nudge_then_full_success_flow(self):
        outcome, llm = self.run_loop(
            [
                ({"role": "assistant", "content": "thinking"}, {"total_tokens": 10}),
                (tool_call("create_file", {"path": "x.py", "content": "z = 1\n"}, "c1"), {"total_tokens": 10}),
                (tool_call("verify", {}, "c2"), {"total_tokens": 10}),
                (tool_call("done", {"summary": "created x.py"}, "c3"), {"total_tokens": 10}),
            ]
        )
        self.assertTrue(outcome.success, outcome.reason)
        self.assertEqual(outcome.steps, 4)
        self.assertEqual(outcome.tokens, 40)
        self.assertFalse(outcome.usage_estimated)
        self.assertIn("nudging once", "\n".join(self.logs))
        self.assertTrue((self.root / "x.py").is_file())

    def test_malformed_arguments_are_returned_as_text(self):
        config = make_config(self.root, max_steps=2)
        outcome, llm = self.run_loop(
            [
                (tool_call("create_file", "{not json", "c1"), {"total_tokens": 10}),
                ({"role": "assistant", "content": "hmm"}, {"total_tokens": 10}),
            ],
            config=config,
            tools=Tools(self.root, config, ""),
        )
        self.assertFalse(outcome.success)
        tool_messages = [m for m in llm.seen[-1] if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        payload = json.loads(tool_messages[0]["content"])
        self.assertFalse(payload["ok"])
        self.assertIn("Malformed tool arguments", payload["output"])

    def test_multiple_tool_calls_run_in_order(self):
        multi = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "create_file", "arguments": json.dumps({"path": "one.py", "content": "1\n"})}},
                {"id": "b", "type": "function", "function": {"name": "create_file", "arguments": json.dumps({"path": "two.py", "content": "2\n"})}},
            ],
        }
        config = make_config(self.root, max_steps=1)
        self.run_loop(
            [(multi, {"total_tokens": 10})],
            config=config,
            tools=Tools(self.root, config, ""),
        )
        self.assertTrue((self.root / "one.py").is_file())
        self.assertTrue((self.root / "two.py").is_file())

    def test_step_cap_stops_and_reports(self):
        config = make_config(self.root, max_steps=2)
        outcome, llm = self.run_loop(
            [(tool_call("read_file", {"path": "missing.txt"}, f"c{i}"), {"total_tokens": 10}) for i in range(5)],
            config=config,
            tools=Tools(self.root, config, ""),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.stopped_by, "max_steps")
        self.assertEqual(outcome.steps, 2)
        self.assertIn("step cap reached", outcome.reason)

    def test_token_budget_stops(self):
        config = make_config(self.root, token_budget=100)
        outcome, llm = self.run_loop(
            [(tool_call("read_file", {"path": "missing.txt"}, "c1"), {"total_tokens": 100})],
            config=config,
            tools=Tools(self.root, config, ""),
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.stopped_by, "token_budget")
        self.assertEqual(outcome.steps, 1)

    def test_missing_usage_is_estimated_and_flagged(self):
        config = make_config(self.root, max_steps=1)
        outcome, _ = self.run_loop(
            [(tool_call("read_file", {"path": "missing.txt"}, "c1"), None)],
            config=config,
            tools=Tools(self.root, config, ""),
        )
        self.assertTrue(outcome.usage_estimated)
        self.assertGreater(outcome.tokens, 0)


if __name__ == "__main__":
    unittest.main()
