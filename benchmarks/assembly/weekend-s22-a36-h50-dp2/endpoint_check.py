"""窗口外：真实模型、真实帧、现有WebSocket服务handler与用户WireClient。"""
import asyncio
import json
import sys
import threading
from pathlib import Path

import numpy as np
import torch


def verify_endpoint(trainer, native, repo):
    sys.path.insert(0, str(repo.parent / "handoff/weekend41"))
    sys.path.insert(0, str(repo.parent / "handoff/frontop-h50"))
    from server_s22_a36 import Policy, metadata
    from contract import FIXED, NAMES, PROTOCOL, TASK
    from h50_wire import WireClient
    from deployment.model_server.tools import msgpack_numpy
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    from websockets.asyncio.server import serve

    ds = trainer.mix.datasets[0]
    seeds = json.loads((ds.dataset_path / "seeds.json").read_text())
    raw = ds.get_step_data(seeds.index(54003), 1)
    expected = ds._pack_sample(ds.transforms({k: v.copy() for k, v in raw.items()}))
    views = [np.asarray(im) for im in expected['image']]
    state = raw['state.full41'][0]
    model = native._unwrap_model(trainer.accelerator, trainer.model)
    model.eval()
    stats = json.loads((trainer.output_path/'dataset_statistics.json').read_text())['new_embodiment']
    policy = Policy(model, stats)
    np.testing.assert_array_equal(policy.prepare(views, state, TASK)['state'], expected['state'])
    server = WebsocketPolicyServer(policy, metadata=metadata('SHORT-BENCHMARK-IN-MEMORY-NO-CHECKPOINT'))
    ready = threading.Event()
    context = {}

    async def serving():
        context['loop'] = asyncio.get_running_loop()
        context['stop'] = asyncio.Event()
        async with serve(server._handler, '127.0.0.1', 0, compression=None, max_size=None) as ws:
            context['port'] = ws.sockets[0].getsockname()[1]
            ready.set()
            await context['stop'].wait()

    thread = threading.Thread(target=lambda: asyncio.run(serving()), daemon=True)
    thread.start()
    assert ready.wait(10), '诊断服务未就绪'
    client = WireClient(f"ws://127.0.0.1:{context['port']}", msgpack_numpy, 60)
    try:
        meta = client.metadata
        assert (meta['protocol'], meta['names'], meta['action_horizon']) == (PROTOCOL, NAMES, 50)
        payload = dict(views=views, state=state, task=TASK, policy_seed=0, chunk_index=0)
        reply = client.predict_action(payload)
        assert reply['ok'], reply
        actions = reply['data']['actions']
        assert actions.shape == (50, 41) and np.isfinite(actions).all() and not actions[:, FIXED].any()
        poisoned = state.copy()
        poisoned[list(range(14)) + FIXED] += 1000
        payload['state'] = poisoned
        other = client.predict_action(payload)
        assert other['ok'], other
        np.testing.assert_array_equal(actions, other['data']['actions'])
        result = dict(status='passed', evidence='真实GPU模型在短测更新后，通过既有服务handler与WireClient收发；不是FunSim闭环',
                      seed=54003, frame=1, model_state=[1,22], model_action=[1,50,36], wire_action=list(actions.shape),
                      fixed_zero=FIXED, ignored_state_perturbation_identical=True,
                      checkpoint_reload=False, simulator_execution=False, metadata=meta)
        (trainer.output_path/'endpoint.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    finally:
        client.close()
        context['loop'].call_soon_threadsafe(context['stop'].set)
        thread.join(10)
        assert not thread.is_alive()
