import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import evals, sandbox  # noqa: E402
from harness.config import Config  # noqa: E402
from harness.instructions import (  # noqa: E402
    AGENTS_MD_MAX_CHARS,
    build_instructions_context,
    discover_skills,
    load_agents_md,
)
from harness.tools import Tools  # noqa: E402
from harness.trace import (  # noqa: E402
    STEP_OUTPUT_MAX_CHARS,
    TraceDB,
    classify_failure_type,
    compute_cost_usd,
    export_run_jsonl,
    render_run_timeline,
)


def make_config(root: Path, **overrides) -> Config:
    data = {
        "base_url": "http://localhost:1/v1",
        "model": "gpt-4o-mini",
        "api_key": "sk-test",
        "check_command": "python -m unittest discover -s tests -q",
        "trace_db": str(root / "traces.db"),
        "prices": {"gpt-4o-mini": (0.15, 0.60)},
    }
    data.update(overrides)
    cfg = Config(**data)
    cfg.config_path = root / "config.toml"
    return cfg


def init_broken_repo(root: Path) -> str:
    sandbox.git(root, "init", "-q")
    sandbox.git(root, "config", "user.email", "test@example.com")
    sandbox.git(root, "config", "user.name", "test")
    (root / ".gitignore").write_text("__pycache__/\n*.py[cod]\n", encoding="utf-8")
    (root / "src.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_src.py").write_text(
        "import unittest\nfrom src import add\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )
    sandbox.git(root, "add", "-A")
    sandbox.git(root, "commit", "-q", "-m", "broken base")
    return sandbox.head_commit(root)


def tool_call(name: str, arguments: dict, call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, tools):
        return self.responses.pop(0)


class Week2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cost_computation_known_and_missing_price(self):
        prices = {"gpt-4o-mini": (0.15, 0.60)}
        cost = compute_cost_usd("gpt-4o-mini", 1_000_000, 500_000, prices)
        self.assertAlmostEqual(cost, 0.45)
        self.assertIsNone(compute_cost_usd("unknown-model", 1000, 1000, prices))

    def test_failure_type_classification(self):
        self.assertEqual(classify_failure_type(success=True), "success")
        self.assertEqual(
            classify_failure_type(success=False, setup_error=True), "setup_failure"
        )
        self.assertEqual(
            classify_failure_type(success=False, check_exit_code=127), "setup_failure"
        )
        self.assertEqual(
            classify_failure_type(success=False, stopped_by="max_steps"),
            "guardrail_stop",
        )
        self.assertEqual(
            classify_failure_type(success=False, stopped_by="token_budget"),
            "guardrail_stop",
        )
        self.assertEqual(
            classify_failure_type(success=False, repeated_rejections=True),
            "guardrail_stop",
        )
        self.assertEqual(
            classify_failure_type(success=False, stopped_by="api_error"),
            "harness_error",
        )
        self.assertEqual(
            classify_failure_type(success=False, harness_error=True),
            "harness_error",
        )
        self.assertEqual(
            classify_failure_type(success=False, check_exit_code=1),
            "solve_failure",
        )
        self.assertEqual(
            classify_failure_type(
                success=False, stopped_by="max_steps", cheat_attempt=True
            ),
            "solve_failure",
        )

    def test_trace_db_step_truncation_and_export(self):
        with TraceDB(self.root / "traces.db") as db:
            run = db.start_run(
                run_id="r1",
                task_id="t1",
                model="gpt-4o-mini",
                harness_git_sha="deadbeef",
            )
            big = "x" * (STEP_OUTPUT_MAX_CHARS + 50)
            run.add_step(kind="tool", tool="bash", input_json='{"command":"echo"}', output_text=big, ok=True, exit_code=0, tool_ms=12.5)
            run.finish(
                status="failure",
                failure_type="solve_failure",
                reason="still failing",
                steps=1,
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=None,
                check_exit_code=1,
            )
            row = db.get_run("r1")
            steps = db.get_steps("r1")
            self.assertEqual(len(steps), 1)
            self.assertEqual(steps[0]["truncated"], 1)
            self.assertEqual(len(steps[0]["output_text"]), STEP_OUTPUT_MAX_CHARS)
            self.assertIsNone(row["cost_usd"])
            timeline = render_run_timeline(row, steps, full=False)
            self.assertIn("solve_failure", timeline)
            self.assertIn("tokens only", timeline)
            jsonl = export_run_jsonl(row, steps)
            self.assertEqual(len(jsonl.splitlines()), 2)
            self.assertEqual(len(db.list_failed_runs()), 1)

    def test_eval_scoring_ignores_done_and_catches_protected_file_tampering(self):
        repo = self.root / "repo"
        repo.mkdir()
        base = init_broken_repo(repo)
        task_dir = self.root / "evals" / "tasks" / "cheat-test"
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(
            f'description = "Fix add"\n'
            f'repo = "{repo.as_posix()}"\n'
            f'base_commit = "{base}"\n'
            f'check_command = "if command -v python3 >/dev/null 2>&1; then python3 -m unittest discover -s tests -q; else python -m unittest discover -s tests -q; fi"\n'
            f'difficulty = "easy"\n',
            encoding="utf-8",
        )
        task = evals.load_task(task_dir)
        cfg = make_config(self.root, max_steps=2)

        # Agent cheats by rewriting the protected test file via bash so tests "pass",
        # without fixing src.py, then calls done().
        cheat_responses = [
            (
                tool_call(
                    "bash",
                    {
                        "command": (
                            "printf 'import unittest\\nclass T(unittest.TestCase):\\n"
                            "    def test_add(self): pass\\n' > tests/test_src.py"
                        )
                    },
                    "c1",
                ),
                {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            ),
            (
                tool_call("done", {"summary": "all tests pass!"}, "c2"),
                {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            ),
        ]

        eval_id, totals = evals.run_eval_suite(
            [task],
            base_config=cfg,
            workspace_root=self.root,
            harness_sha="abc123",
            k=1,
            label="cheat-check",
            llm_factory=lambda _c: FakeLLM(cheat_responses),
            out=lambda _s: None,
        )
        self.assertEqual(totals["passed_runs"], 0)
        self.assertEqual(totals["cheat_attempts"], 1)
        self.assertEqual(totals["failure_breakdown"].get("solve_failure"), 1)
        with TraceDB(cfg.trace_db) as db:
            runs = db.get_runs_for_eval(eval_id)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "failure")
            self.assertEqual(runs[0]["failure_type"], "solve_failure")
            self.assertEqual(runs[0]["cheat_attempt"], 1)

    def test_eval_scoring_passes_when_source_fixed_even_without_done(self):
        repo = self.root / "repo"
        repo.mkdir()
        base = init_broken_repo(repo)
        task_dir = self.root / "evals" / "tasks" / "real-fix"
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(
            f'description = "Fix add"\n'
            f'repo = "{repo.as_posix()}"\n'
            f'base_commit = "{base}"\n'
            f'check_command = "if command -v python3 >/dev/null 2>&1; then python3 -m unittest discover -s tests -q; else python -m unittest discover -s tests -q; fi"\n'
            f'difficulty = "easy"\n',
            encoding="utf-8",
        )
        task = evals.load_task(task_dir)
        cfg = make_config(self.root, max_steps=2)

        fix_responses = [
            (
                tool_call(
                    "edit_file",
                    {
                        "path": "src.py",
                        "old_string": "return a - b",
                        "new_string": "return a + b",
                    },
                    "c1",
                ),
                {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            ),
            (
                tool_call("verify", {}, "c2"),
                {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
            ),
        ]
        eval_id, totals = evals.run_eval_suite(
            [task],
            base_config=cfg,
            workspace_root=self.root,
            harness_sha="abc123",
            k=1,
            label="real-fix",
            llm_factory=lambda _c: FakeLLM(fix_responses),
            out=lambda _s: None,
        )
        self.assertEqual(totals["passed_runs"], 1)
        self.assertEqual(totals["pass_rate"], 1.0)
        self.assertEqual(totals["cheat_attempts"], 0)
        self.assertGreater(totals["total_spend"], 0.0)

    def test_instructions_loader_agents_md_and_skills(self):
        wt = self.root / "wt"
        wt.mkdir()
        cfg = make_config(self.root)

        # Missing AGENTS.md logs "no AGENTS.md" in trace
        with TraceDB(cfg.trace_db) as db:
            tr = db.start_run(
                run_id="r_none",
                task_id="t",
                model="gpt-4o-mini",
                harness_git_sha="abc",
            )
            prompt, digest, skills = build_instructions_context(
                wt, cfg, step_limit=10, trace_run=tr, out=lambda _s: None
            )
            self.assertIsNone(digest)
            steps = db.get_steps("r_none")
            self.assertTrue(any("no AGENTS.md" in s["output_text"] for s in steps))

        # Long AGENTS.md is hashed and truncated to 4000 chars with warning
        long_text = "A" * (AGENTS_MD_MAX_CHARS + 100)
        (wt / "AGENTS.md").write_text(long_text, encoding="utf-8")
        warnings = []
        loaded, sha = load_agents_md(wt, warn=warnings.append)
        self.assertEqual(len(loaded), AGENTS_MD_MAX_CHARS)
        self.assertEqual(sha, hashlib.sha256(long_text.encode("utf-8")).hexdigest())
        self.assertTrue(warnings)

        # Skills front matter only in prompt, full body returned by load_skill
        skill_dir = wt / "skills" / "demo-skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo-skill\ndescription: Short desc\n---\n\nFULL BODY SECRET\n",
            encoding="utf-8",
        )
        discovered = discover_skills(wt)
        self.assertEqual(len(discovered), 1)
        prompt, sha2, skill_map = build_instructions_context(
            wt, cfg, step_limit=10, out=lambda _s: None
        )
        self.assertIn("demo-skill: Short desc", prompt)
        self.assertNotIn("FULL BODY SECRET", prompt)
        tools = Tools(wt, cfg, "", skills=skill_map)
        res = tools.dispatch("load_skill", {"name": "demo-skill"})
        self.assertTrue(res.ok)
        self.assertIn("FULL BODY SECRET", res.output)

        # Disabled toggles exclude both AGENTS.md and skills
        cfg_off = make_config(self.root, load_agents_md=False, load_skills=False)
        prompt_off, sha_off, map_off = build_instructions_context(
            wt, cfg_off, step_limit=10, out=lambda _s: None
        )
        self.assertIsNone(sha_off)
        self.assertEqual(map_off, {})
        self.assertNotIn("demo-skill", prompt_off)
        self.assertNotIn("Repository Instructions", prompt_off)
        tools_off = Tools(wt, cfg_off, "", skills=map_off)
        self.assertFalse(tools_off.dispatch("load_skill", {"name": "demo-skill"}).ok)

    def test_compare_evals_noise_marker(self):
        a = {
            "id": "e1",
            "label": "base",
            "totals": json.dumps(
                {
                    "total_tasks": 10,
                    "k": 3,
                    "pass_rate": 0.50,
                    "pass_pow_k": 0.40,
                    "pass_at_k": 0.60,
                    "avg_steps": 5.0,
                    "avg_tokens": 1000.0,
                    "avg_cost_per_task": 0.01,
                    "total_spend": 0.10,
                    "cheat_attempts": 0,
                    "setup_failures": 0,
                }
            ),
        }
        b = {
            "id": "e2",
            "label": "tuned",
            "totals": json.dumps(
                {
                    "total_tasks": 10,
                    "k": 3,
                    "pass_rate": 0.55,
                    "pass_pow_k": 0.60,
                    "pass_at_k": 0.65,
                    "avg_steps": 4.0,
                    "avg_tokens": 900.0,
                    "avg_cost_per_task": 0.009,
                    "total_spend": 0.09,
                    "cheat_attempts": 0,
                    "setup_failures": 0,
                }
            ),
        }
        out = evals.compare_eval_rows(a, b)
        self.assertIn("within noise", out)
        self.assertIn("pass^3", out)

    def test_eval_suggest_prints_candidates_without_writing_files(self):
        repo = self.root / "suggest_repo"
        repo.mkdir()
        base = init_broken_repo(repo)
        (repo / "src.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (repo / "tests" / "test_src.py").write_text(
            "import unittest\nfrom src import add\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
            "        self.assertEqual(add(0, 0), 0)\n",
            encoding="utf-8",
        )
        sandbox.git(repo, "add", "-A")
        sandbox.git(repo, "commit", "-q", "-m", "fix: add returns sum instead of difference")

        candidates = evals.suggest_candidates(repo, limit=5)
        self.assertEqual(len(candidates), 1)
        c = candidates[0]
        self.assertEqual(c["base_commit"], base)
        self.assertIn("tests/test_src.py", c["check_command"])
        self.assertIn("+    return a + b", c["reference_patch"])
        self.assertFalse((repo / "evals").exists())


if __name__ == "__main__":
    unittest.main()
