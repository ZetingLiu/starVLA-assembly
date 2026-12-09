"""W&B 代理准入、服务端确认与故障补传；独立于 GPU 训练进程。"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import urlsplit

API = "https://api.wandb.ai/graphql"
DEFAULT_PROXY = "http://127.0.0.1:7898"
DEFAULT_KEY = "/data/zetingliu_6000d/.wandb_api_key"


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def proxy_env(proxy, key_file):
    """禁止从 tmux/global 环境继承另一条失效代理；凭据只在环境中传递。"""
    parts = urlsplit(proxy)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        raise ValueError("W&B 需要不带凭据的显式 HTTP(S) 代理 URL")
    env = dict(os.environ)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
                 "WANDB_HTTP_PROXY", "WANDB_HTTPS_PROXY"):
        env[name] = proxy
    for name in ("NO_PROXY", "no_proxy"):
        env[name] = "localhost,127.0.0.1,::1"
    env["WANDB_API_KEY"] = Path(key_file).read_text().strip()
    env["WANDB_BASE_URL"] = "https://api.wandb.ai"
    env["WANDB_MODE"] = "online"
    env["WANDB_CONSOLE"] = "off"
    return env


class Server:
    def __init__(self, proxy, key_file):
        import requests
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.proxies = {"http": proxy, "https": proxy}
        self.session.auth = ("api", Path(key_file).read_text().strip())

    def query(self, query, variables=None):
        # 每轮有界；故障由外层退避，不能阻塞训练或无限卡在 SDK 内部。
        response = self.session.post(API, json={"query": query, "variables": variables or {}}, timeout=(5, 12))
        if response.status_code != 200:
            raise RuntimeError(f"W&B HTTP {response.status_code}")
        data = response.json()
        if data.get("errors") or "data" not in data:
            raise RuntimeError("W&B GraphQL 请求未成功")
        return data["data"]

    def preflight(self):
        successes = 0
        for attempt in range(6):
            try:
                if self.query("query { viewer { username } }").get("viewer"):
                    successes += 1
                    if successes >= 3:
                        return {"authenticated_checks": successes, "attempts": attempt + 1}
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError("W&B 代理认证准入失败；未启动训练，未创建 W&B run")

    def status(self, identity):
        data = self.query("""query($project:String!,$entity:String!,$run:String!){
          project(name:$project,entityName:$entity){run(name:$run){id name state summaryMetrics historyLineCount}}
        }""", {"entity": identity["entity"], "project": identity["project"], "run": identity["id"]})
        run = (data.get("project") or {}).get("run")
        if not run:
            raise RuntimeError("原 W&B run 不存在；禁止自动创建替代 run")
        summary = json.loads(run["summaryMetrics"] or "{}")
        return {"storage_id": run["id"], "state": run["state"], "step": int(summary.get("_step", -1)),
                "history_rows": run["historyLineCount"], "summary": summary}

    def metric_row(self, identity, step):
        data = self.query("""query($project:String!,$entity:String!,$run:String!,$lo:Int64!,$hi:Int64!){
          project(name:$project,entityName:$entity){run(name:$run){history(minStep:$lo,maxStep:$hi,samples:5)}}
        }""", {"entity": identity["entity"], "project": identity["project"], "run": identity["id"],
               "lo": max(0, step-1), "hi": step+1})
        rows = [json.loads(row) for row in data["project"]["run"]["history"]]
        return next((row for row in rows if row.get("_step") == step), {})

    def stream(self, identity, payload, deadline):
        # 与当前 SDK FileStreamApi 相同的按行 offset 协议；重试同一批不会 append 重复行。
        url = "https://api.wandb.ai/files/{entity}/{project}/{id}/file_stream".format(**identity)
        for attempt in range(5):
            if time.monotonic() >= deadline:
                raise TimeoutError("本轮补传超过预算")
            try:
                response = self.session.post(url, json=payload, timeout=(5, 12))
                if response.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(min(2 ** attempt, 8))
        raise RuntimeError("W&B 上传请求失败，保留本地记录等待下轮重试")

    def update_summary(self, remote, summary):
        # Public API Summary.update 使用同一 mutation；保留已有非训练字段。
        merged = dict(remote["summary"], **summary)
        self.query("""mutation($id:String,$summary:JSONString){
          upsertBucket(input:{id:$id,summaryMetrics:$summary}){bucket{id}}
        }""", {"id": remote["storage_id"], "summary": json.dumps(merged)})


def identity_from_run(run_dir):
    info = read_json(run_dir / "wandb_run.json")
    if not info:
        return None
    # 使用原始运行证据，绝不从最新 run/symlink 猜测身份。
    parts = urlsplit(info["url"]).path.strip("/").split("/")
    if len(parts) != 4 or parts[2] != "runs" or parts[3] != info["id"]:
        raise ValueError("wandb_run.json 的 ID 与 URL 不一致")
    return {"entity": parts[0], "project": parts[1], "id": parts[3]}


def source_file(run_dir, identity):
    sources = list((run_dir / "wandb").glob(f"wandb/run-*/run-{identity['id']}.wandb"))
    if len(sources) != 1:
        raise RuntimeError("预期唯一原始 .wandb 文件")
    return sources[0]


def has_fatal_filestream(source):
    log = source.parent / "logs/debug-internal.log"
    if not log.exists():
        return False
    # 只接受不可恢复的上传线程错误，普通 EOF 或读取服务端失败不允许第二个 writer。
    return "filestream: fatal error:" in log.read_text(errors="replace")


def snapshot(source, destination, expected_id):
    """只复制已写入的完整 protobuf 记录；绝不 truncate 原日志。"""
    from wandb.sdk.internal.datastore import DataStore
    from wandb.proto.wandb_internal_pb2 import Record

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "files").mkdir(exist_ok=True)
    for name in ("wandb-metadata.json", "requirements.txt"):
        original = source.parent / "files" / name
        if original.exists():
            shutil.copy2(original, destination / "files" / name)
    target = destination / source.name
    size = source.stat().st_size
    with source.open("rb") as src, target.open("wb") as dst:
        remaining = size
        while remaining:
            chunk = src.read(min(1024 * 1024, remaining))
            if not chunk:
                raise RuntimeError("源日志在复制时变短")
            dst.write(chunk)
            remaining -= len(chunk)
    ds = DataStore()
    ds.open_for_scan(str(target))
    complete_offset = ds.get_offset()
    last_step = -1
    rows = 0
    final = False
    exit_code = None
    run_ids = set()
    latest = {}
    history = []
    summary = {}
    try:
        while True:
            try:
                data = ds.scan_data()
            except AssertionError:
                if ds.in_last_block():
                    break
                raise
            if data is None:
                break
            record = Record()
            record.ParseFromString(data)
            kind = record.WhichOneof("record_type")
            if kind == "run":
                run_ids.add(record.run.run_id)
            if kind == "history":
                row = {(item.key or ".".join(item.nested_key)): json.loads(item.value_json)
                       for item in record.history.item}
                step = int(row.get("_step", -1))
                if step <= last_step:
                    raise RuntimeError("本地 history step 不单调；拒绝覆盖远端历史")
                last_step, latest = step, row
                history.append(row)
                summary.update(row)
                rows += 1
            if kind == "exit":
                exit_code = record.exit.exit_code
            final = final or kind == "final"
            complete_offset = ds.get_offset()
    finally:
        ds.close()
    if run_ids != {expected_id} or last_step < 0:
        raise RuntimeError("快照 run ID 不匹配或没有历史记录")
    with target.open("r+b") as dst:
        dst.truncate(complete_offset)
    with (destination / "history.jsonl").open("w") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")
    result = {"step": last_step, "history_rows": rows, "final": final, "exit_code": exit_code,
              "summary": summary,
              "source_bytes": size, "complete_bytes": complete_offset, "latest": latest}
    write_json(destination / "snapshot.json", result)
    return result


def recovery_allowed(fatal, writer_exited):
    return fatal or writer_exited


def verified(server, snap):
    """检查服务端确认，CLI 的 done/exit=0 本身不算上传成功。"""
    if server["step"] != snap["step"] or server["history_rows"] != snap["history_rows"]:
        return False
    for key in ("action_dit_loss", "grad_norm"):
        if key in snap["latest"] and (server["summary"].get(key) != snap["latest"][key]
                or server.get("history_latest", {}).get(key) != snap["latest"][key]):
            return False
    return not snap["final"] or server["state"] == ("finished" if snap.get("exit_code") == 0 else "failed")


def sync_snapshot(run_dir, source, identity, server, env, remote, timeout):
    recovery = run_dir / "wandb_recovery"
    snap_dir = recovery / source.parent.name
    snap = snapshot(source, snap_dir, identity["id"])
    exit_path = run_dir / "exit_code"
    if exit_path.exists():
        snap.update(final=True, exit_code=int(exit_path.read_text()))
    if remote["step"] > snap["step"] or remote["history_rows"] > snap["history_rows"]:
        raise RuntimeError("远端历史超出本地快照；拒绝回退或覆盖未知记录")
    history = (snap_dir / "history.jsonl").read_text().splitlines()
    previous = read_json(recovery / "upload_progress.json", {})
    # 首次修复重放全部原始行以补齐中间缺口；之后仍重放尾行，修复 SDK 未完成的尾记录。
    start = max(0, min(remote["history_rows"], previous.get("history_rows", 0))-1)
    deadline = time.monotonic() + timeout
    for offset in range(start, len(history), 100):
        server.stream(identity, {"files": {"wandb-history.jsonl": {
            "offset": offset, "content": history[offset:offset+100]}}, "complete": False}, deadline)
        write_json(recovery / "upload_progress.json", {"id": identity["id"],
                   "history_rows": min(offset+100, len(history)), "time": time.time()})
    # summary 仅在所有 history 请求成功后更新；它不是上传历史成功的替代证据。
    for attempt in range(3):
        try:
            server.update_summary(remote, snap["summary"])
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)
    final_payload = {"complete": False}
    if snap["final"] and snap["exit_code"] is not None:
        final_payload = {"complete": True, "exitcode": snap["exit_code"]}
    server.stream(identity, final_payload, deadline)
    confirmed = None
    for attempt in range(12):
        if time.monotonic() >= deadline:
            break
        try:
            confirmed = server.status(identity)
            confirmed["history_latest"] = server.metric_row(identity, snap["step"])
        except Exception:
            time.sleep(5)
            continue
        if verified(confirmed, snap):
            result = {"time": time.time(), "id": identity["id"], "snapshot_step": snap["step"],
                      "server_step": confirmed["step"], "history_rows": confirmed["history_rows"],
                      "state": confirmed["state"], "final": snap["final"], "verified": True}
            write_json(recovery / "last_verified.json", result)
            print("WANDB_RECOVERY_VERIFIED", json.dumps(result), flush=True)
            return result
        # history 索引与 summary 会异步更新；给服务端时间完成持久化，再严格核验。
        time.sleep(5)
    raise RuntimeError("W&B 补传返回，但服务端步数/行数/实际 history 数值尚未确认；下轮重试")


def watch(args):
    run_dir = args.run_dir.resolve()
    env = proxy_env(args.proxy, args.key_file)
    server = Server(args.proxy, args.key_file)
    # 同一 run 只能有一个补传者；进程退出自动释放锁。
    with (run_dir / "wandb_guard.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("此 run 已有 W&B guard，拒绝重复启动")
        last_sync = 0.0
        while True:
            now = time.time()
            health = {"time": now, "guard_pid": os.getpid(), "proxy": args.proxy}
            try:
                identity = identity_from_run(run_dir)
                heartbeat = read_json(run_dir / "heartbeat.json", {})
                exit_path = run_dir / "exit_code"
                exited = exit_path.exists()
                health.update(local_step=heartbeat.get("step"), heartbeat_age_s=now-heartbeat.get("time", now),
                              training_exit_code=int(exit_path.read_text()) if exited else None)
                if not identity:
                    health["status"] = "waiting_for_online_init"
                    if exited:
                        health["status"] = "training_exited_without_wandb"
                        write_json(run_dir / "wandb_health.json", health)
                        return 1
                else:
                    source = source_file(run_dir, identity)
                    fatal = has_fatal_filestream(source)
                    remote = server.status(identity)
                    health.update(server_step=remote["step"], server_state=remote["state"], fatal_filestream=fatal)
                    lag = int(heartbeat.get("step", 0)) - remote["step"]
                    health["lag_steps"] = lag
                    health["status"] = "degraded" if lag > 120 or remote["state"] == "crashed" else ("recovery_active" if fatal else "healthy")
                    # 普通断连时仍由 native SDK 重试；只在明确 fatal 或进程退出后接管。
                    due = now-last_sync >= args.recovery_interval
                    if recovery_allowed(fatal, exited) and (due or exited):
                        health["status"] = "recovering"
                        write_json(run_dir / "wandb_health.json", health)
                        last_sync = now
                        result = sync_snapshot(run_dir, source, identity, server, env, remote, args.sync_timeout)
                        health.update(status="recovered", recovery=result, server_step=result["server_step"],
                                      server_state=result["state"])
                        health["lag_steps"] = int(heartbeat.get("step", 0))-result["server_step"]
                        if exited:
                            health["status"] = "synced_after_exit"
                            write_json(run_dir / "wandb_health.json", health)
                            return 0
                    elif fatal and health["heartbeat_age_s"] < 120:
                        # 原上传线程已结束；每分钟维持真实运行心跳，避免 5 分钟补传间隔被误判。
                        server.stream(identity, {"complete": False}, time.monotonic()+30)
            except Exception as exc:
                # 不将可能含凭据或内部响应的网络异常正文写入日志。
                health.update(status="degraded", error_type=type(exc).__name__)
                if type(exc) is RuntimeError:
                    health["reason"] = str(exc)
                print("WANDB_GUARD_DEGRADED", type(exc).__name__, flush=True)
            write_json(run_dir / "wandb_health.json", health)
            print("WANDB_HEALTH", json.dumps(health, ensure_ascii=False), flush=True)
            if args.once:
                return 0 if health["status"] in {"healthy", "recovery_active", "recovered", "synced_after_exit"} else 1
            time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "watch"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--proxy", default=os.environ.get("ASSEMBLY_WANDB_PROXY", DEFAULT_PROXY))
    parser.add_argument("--key-file", default=DEFAULT_KEY)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--recovery-interval", type=float, default=300)
    parser.add_argument("--sync-timeout", type=float, default=180)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if min(args.interval, args.recovery_interval, args.sync_timeout) <= 0:
        parser.error("时间间隔必须大于 0")
    if args.command == "preflight":
        proxy_env(args.proxy, args.key_file)
        result = Server(args.proxy, args.key_file).preflight()
        print("WANDB_NETWORK_PREFLIGHT", json.dumps(result), flush=True)
        return 0
    if args.run_dir is None or not args.run_dir.is_dir():
        parser.error("watch 需要已有的 --run-dir")
    return watch(args)


if __name__ == "__main__":
    sys.exit(main())
