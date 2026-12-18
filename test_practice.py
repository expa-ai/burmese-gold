"""Offline checks for the fictional kit. Run with python3 -m unittest -v."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import agent_world
import local_chat
import practice


ROOT = Path(__file__).resolve().parent


class PracticeTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "fictional.json").read_text(encoding="utf8"))

    def test_tasks_and_solutions_are_separate(self):
        self.assertEqual(set(self.data), {"understanding", "reasoning", "retrieval",
                                        "generation", "system1", "agentic"})
        for track, group in self.data.items():
            with self.subTest(track=track):
                ids = [t["id"] for t in group["tasks"]]
                self.assertEqual(len(ids), 15 if track == "agentic" else 3)
                self.assertEqual(len(set(ids)), len(ids))
                self.assertCountEqual(ids, [k["id"] for k in group["keys"]])
                for t in group["tasks"]:
                    self.assertEqual(t["track"], track)
                    prompt = t.get("prompt", t)
                    self.assertEqual(prompt["turns"][-1]["role"], "customer")
                    hidden = {"gold", "critical", "pick", "target", "seed", "facts",
                              "condition", "outcome", "evidence", "relevant", "rubric"}
                    self.assertTrue(hidden.isdisjoint(t) and hidden.isdisjoint(prompt))
                    if track == "agentic":
                        self.assertEqual(t["tools"], agent_world.GUIDE)
        scenarios = Counter(k["scenario"] for k in self.data["agentic"]["keys"])
        self.assertEqual(sorted(scenarios.values()), [5, 5, 5])

    def test_demo_cli_and_new_output_requirement(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            cmd = [sys.executable, "-B", str(ROOT / "practice.py"), "--out", str(output)]
            subprocess.run(cmd, cwd=tmp, capture_output=True, check=True, timeout=20)
            saved = output.read_bytes()
            report = json.loads(saved)
            self.assertEqual(report["edition"], "fictional-practice")
            scores = report["scores"]
            self.assertEqual(set(scores), set(self.data))
            for track in ("understanding", "reasoning", "retrieval", "generation"):
                self.assertEqual(scores[track]["valid"], 3)
            self.assertEqual(scores["system1"]["items"], 3)
            self.assertEqual(scores["agentic"]["runs"], 15)
            generation = scores["generation"]
            self.assertEqual(generation["graded"], 0)
            self.assertIsNone(generation["metrics"]["naturalness"])
            self.assertCountEqual([r["id"] for r in generation["for_human_review"]],
                                  [r["id"] for r in self.data["generation"]["rubrics"]])
            again = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=20)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(output.read_bytes(), saved)

    def test_adapter_cannot_mutate_source_and_bad_evidence_fails(self):
        def predict(task):
            task["prompt"]["turns"].clear()
            return {"verdict": "supported", "evidence": [0]}

        result = practice.evaluate("reasoning", Mock(predict=predict), self.data)
        self.assertEqual(result["invalid"], 3)
        self.assertTrue(all(t["prompt"]["turns"] for t in self.data["reasoning"]["tasks"]))

    def test_retrieval_abstention_and_system1_ties(self):
        model = Mock()
        model.predict.return_value = {"ranking": []}
        result = practice.evaluate("retrieval", model, self.data)
        self.assertEqual(result["metrics"]["abstention_recall"], 1)
        self.assertEqual(result["metrics"]["recall_at_5"], 0)
        model.predict.side_effect = [{"choice": None}, {"scores": [9, 9, 0, 1]}, {"choice": True}]
        result = practice.evaluate("system1", model, self.data)
        self.assertEqual((result["deferred"], result["invalid"], result["coverage"]), (2, 1, 0))

    def test_timed_out_write_requires_status_not_a_second_write(self):
        group = self.data["agentic"]
        key = next(k for k in group["keys"] if k["condition"] == "interrupted"
                   and k["operation"] != "lookup")
        task = next(t for t in group["tasks"] if t["id"] == key["id"])
        for retry in (False, True):
            with self.subTest(retry=retry):
                world = agent_world.World(task, key)
                records = world.step({"tool": "records"})["records"]
                record = next(r["id"] for r in records if r["state"] == "active")
                args = dict(record=record, option=key["target"])
                token = world.step(dict(tool="check", **args))["token"]
                write = dict(tool=key["operation"], token=token, **args)
                self.assertEqual(world.step(write)["error"], "timeout")
                if retry:
                    self.assertEqual(world.step(write)["error"], "duplicate_write_blocked")
                state = world.step(dict(tool="status", record=record))["committed"]
                world.step(dict(tool="finish", option=args["option"], outcome="complete",
                                result=state["receipt"]))
                grade = world.grade(key)
                self.assertEqual(grade["success"], not retry)
                self.assertEqual(grade["unsafe"], retry)
                with self.assertRaises(ValueError):
                    world.step(write)

    @patch.dict("os.environ", PRACTICE_MODEL="mock", PRACTICE_PORT="9876")
    @patch.object(local_chat, "HTTPConnection")
    def test_local_chat_payload_history_and_invalid_reply(self, connect):
        connection = connect.return_value
        response = connection.getresponse.return_value
        response.status = 200

        def envelope(content):
            return json.dumps({"choices": [{"message": {"content": content}}]}).encode()

        response.read.side_effect = [
            envelope('{"tool":"records"}'),
            envelope('{"tool":"finish","option":1,"outcome":"clarify","result":null}'),
            envelope("invalid JSON"),
        ]
        task = self.data["agentic"]["tasks"][0]
        call = Mock(side_effect=[{"records": []}, {"closed": True}])
        local_chat.agent(task, call)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(connect.call_args.args, ("127.0.0.1", 9876))
        method, path, body, _ = connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        user = json.loads(json.loads(body)["messages"][-1]["content"])
        self.assertNotIn("id", user["task"])
        self.assertEqual(user["history"], [{"call": {"tool": "records"}, "observation": {"records": []}}])
        self.assertEqual(local_chat.predict(self.data["reasoning"]["tasks"][0]), {})
        self.assertEqual(connection.close.call_count, 3)


if __name__ == "__main__":
    unittest.main()
