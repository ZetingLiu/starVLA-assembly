"""CPU 回归：补传互斥、身份、完整记录截取和服务端确认。"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "scripts/assembly/wandb_guard.py"
spec = importlib.util.spec_from_file_location("wandb_guard", MODULE)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class GuardTests(unittest.TestCase):
    def test_replay_is_idempotent_and_does_not_finish_live_training(self):
        class FakeServer:
            def __init__(self):
                self.rows = []
                self.summary = {}
                self.payloads = []
                self.state = "running"

            def stream(self, identity, payload, deadline):
                self.payloads.append(payload)
                if payload.get("complete"):
                    self.state = "finished" if payload["exitcode"] == 0 else "failed"
                data = payload.get("files", {}).get("wandb-history.jsonl")
                if data:
                    offset = data["offset"]
                    values = [json.loads(line) for line in data["content"]]
                    self.rows[offset:offset+len(values)] = values

            def update_summary(self, remote, summary):
                self.summary.update(summary)

            def status(self, identity):
                return {"step": self.summary.get("_step", -1), "history_rows": len(self.rows),
                        "summary": dict(self.summary), "state": self.state}

            def metric_row(self, identity, step):
                return next((row for row in self.rows if row["_step"] == step), {})

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "source/run-abc.wandb"
            source.parent.mkdir()
            rows = [{"_step": 1, "action_dit_loss": .5}, {"_step": 10, "action_dit_loss": .125}]
            snap = {"step": 10, "history_rows": 2, "final": False, "latest": rows[-1], "summary": rows[-1]}

            def snapshot(source, destination, expected_id):
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "history.jsonl").write_text("\n".join(map(json.dumps, rows)))
                return dict(snap)

            server = FakeServer()
            with patch.object(g, "snapshot", snapshot):
                for _ in range(2):
                    result = g.sync_snapshot(root, source, {"id": "abc"}, server, {}, server.status({}), 30)
                    self.assertTrue(result["verified"])
            self.assertEqual(server.rows, rows)
            self.assertTrue(all(payload["complete"] is False for payload in server.payloads))
            (root / "exit_code").write_text("0\n")
            with patch.object(g, "snapshot", snapshot):
                result = g.sync_snapshot(root, source, {"id": "abc"}, server, {}, server.status({}), 30)
            self.assertTrue(result["final"])
            self.assertEqual(result["state"], "finished")

    def test_only_fatal_or_exited_writer_allows_recovery(self):
        self.assertFalse(g.recovery_allowed(False, False))
        self.assertTrue(g.recovery_allowed(True, False))
        self.assertTrue(g.recovery_allowed(False, True))

    def test_ack_requires_values_rows_and_final_state(self):
        snap = {"step": 10, "history_rows": 2, "final": False, "latest": {"action_dit_loss": 0.125}}
        remote = {"step": 10, "history_rows": 2, "state": "running", "summary": {"action_dit_loss": 0.125},
                  "history_latest": {"action_dit_loss": 0.125}}
        self.assertTrue(g.verified(remote, snap))
        for field, value in [("step", 9), ("history_rows", 4), ("summary", {"action_dit_loss": 0.25}),
                             ("history_latest", {})]:
            self.assertFalse(g.verified(dict(remote, **{field: value}), snap))
        self.assertFalse(g.verified(remote, dict(snap, final=True)))

    def test_proxy_ignores_stale_environment(self):
        with tempfile.TemporaryDirectory() as name:
            key = Path(name) / "key"
            key.write_text("test-key\n")
            with patch.dict(os.environ, {"ALL_PROXY": "http://127.0.0.1:17897", "NO_PROXY": "*"}):
                env = g.proxy_env("http://127.0.0.1:7898", key)
            for field in ("ALL_PROXY", "https_proxy", "WANDB_HTTPS_PROXY"):
                self.assertEqual(env[field], "http://127.0.0.1:7898")
            self.assertNotEqual(env["NO_PROXY"], "*")
            self.assertEqual(env["WANDB_API_KEY"], "test-key")

    def test_identity_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            p = Path(name)
            (p / "wandb_run.json").write_text(json.dumps({"id": "abc", "url": "https://wandb.ai/e/p/runs/other"}))
            with self.assertRaises(ValueError):
                g.identity_from_run(p)

    def test_snapshot_preserves_source_and_trims_incomplete_tail(self):
        from wandb.proto.wandb_internal_pb2 import Record
        from wandb.sdk.internal.datastore import DataStore
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "run-abc.wandb"
            ds = DataStore()
            ds.open_for_write(str(source))
            run = Record()
            run.run.run_id = "abc"
            ds.write(run)
            for step in (1, 10):
                r = Record()
                r.history.item.add(nested_key=["_step"], value_json=str(step))
                r.history.item.add(nested_key=["action_dit_loss"], value_json="0.125")
                ds.write(r)
            ds.close()
            intact_size = source.stat().st_size
            with source.open("ab") as f:
                f.write(b"\x01\x02\x03")
            before = source.read_bytes()
            snap = g.snapshot(source, root / "copy", "abc")
            self.assertEqual(snap["step"], 10)
            self.assertEqual(snap["history_rows"], 2)
            self.assertEqual(snap["complete_bytes"], intact_size)
            self.assertEqual(source.read_bytes(), before)
            with self.assertRaises(RuntimeError):
                g.snapshot(source, root / "wrong", "other")


if __name__ == "__main__":
    unittest.main()
