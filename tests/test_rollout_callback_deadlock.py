# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from unittest import mock

import pytest
import requests

from areal.api import ParamSpec, WeightUpdateMeta, Worker
from areal.api.cli_args import InferenceEngineConfig, SchedulingSpec
from areal.infra import RolloutController
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.rpc.serialization import serialize_value
from areal.infra.utils.concurrent import get_executor


def _make_controller_config() -> InferenceEngineConfig:
    return InferenceEngineConfig(
        backend="sglang:d1",
        consumer_batch_size=4,
        scheduling_spec=(SchedulingSpec(cpu=1, gpu=1, mem=1),),
    )


class _DummyScheduler:
    def __init__(self) -> None:
        self.workers: list[Worker] = []

    def create_workers(self, job, *args, **kwargs):
        self.workers = [
            Worker(
                id=f"{job.role}/{i}",
                ip="127.0.0.1",
                worker_ports=["8000"],
                engine_ports=["9000"],
            )
            for i in range(job.replicas)
        ]
        return [w.id for w in self.workers]

    def get_workers(self, role, timeout=None):
        return self.workers

    async def create_engine(self, worker_id, engine, engine_name, config):
        return None

    async def async_call_engine(self, worker_id, method, *args, **kwargs):
        return None

    def call_engine(self, worker_id, method, *args, **kwargs):
        return None

    def delete_workers(self, role, reverse_order: bool = False):
        self.workers.clear()


class _DummyInfEngine:
    pass


def _xccl_payload() -> dict:
    meta = WeightUpdateMeta(
        type="xccl",
        nccl_master_address="127.0.0.1",
        nccl_master_port=29500,
        nccl_group_name="test_group",
    )
    specs: list[ParamSpec] = []
    return {
        "meta": serialize_value(meta),
        "param_specs": serialize_value(specs),
    }


def test_rollout_complete_unblocked_while_update_weights_xccl_in_progress():
    """Verify /callback/rollout_complete succeeds while /callback/update_weights_xccl blocks."""
    controller = RolloutController(
        inf_engine=_DummyInfEngine,
        config=_make_controller_config(),
        scheduler=_DummyScheduler(),
    )
    controller._start_callback_server()

    entered_update = threading.Event()
    allow_update_finish = threading.Event()
    resolved_on_loop = threading.Event()

    waiter_loop = asyncio.new_event_loop()
    task_future: asyncio.Future | None = None

    def _run_waiter_loop() -> None:
        nonlocal task_future
        asyncio.set_event_loop(waiter_loop)
        task_future = waiter_loop.create_future()
        task_future.add_done_callback(lambda _f: resolved_on_loop.set())
        waiter_loop.run_forever()

    waiter_thread = threading.Thread(target=_run_waiter_loop, daemon=True)
    waiter_thread.start()
    while task_future is None:
        time.sleep(0.005)

    with controller._futures_lock:
        controller._pending_futures[77] = task_future

    async def _slow_update(meta, param_specs):
        entered_update.set()
        await asyncio.get_running_loop().run_in_executor(
            None, allow_update_finish.wait, 3.0
        )

    try:
        with mock.patch.object(
            controller, "update_weights_from_distributed", side_effect=_slow_update
        ):
            base_url = f"http://{controller.callback_addr}"
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                update_http_fut = pool.submit(
                    requests.post,
                    f"{base_url}/callback/update_weights_xccl",
                    json=_xccl_payload(),
                    timeout=5.0,
                )
                assert entered_update.wait(timeout=2.0)

                resp = requests.post(
                    f"{base_url}/callback/rollout_complete",
                    json={"task_id": 77},
                    timeout=1.0,
                )
                assert resp.status_code == 200
                assert resolved_on_loop.wait(timeout=1.0)

                allow_update_finish.set()
                update_resp = update_http_fut.result(timeout=2.0)
                assert update_resp.status_code == 200
    finally:
        allow_update_finish.set()
        controller._stop_callback_server()
        waiter_loop.call_soon_threadsafe(waiter_loop.stop)
        waiter_thread.join(timeout=2.0)
        waiter_loop.close()


def test_weight_update_executor_not_starved_when_default_executor_saturated():
    """Verify RemoteInfEngine weight-update futures run on an isolated executor scope."""
    config = InferenceEngineConfig(
        experiment_name="exp",
        trial_name="trial",
        request_timeout=5.0,
    )
    engine = RemoteInfEngine(config, backend=mock.Mock())
    engine.logger = mock.Mock()
    engine.addresses = ["127.0.0.1:31000"]

    default_pool = get_executor("default")
    num_default_workers = default_pool._max_workers
    release_blockers = threading.Event()
    all_occupied = threading.Barrier(num_default_workers + 1)

    def _occupy_default_worker() -> None:
        all_occupied.wait(timeout=2.0)
        release_blockers.wait(timeout=5.0)

    blocker_futs = [
        default_pool.submit(_occupy_default_worker) for _ in range(num_default_workers)
    ]
    all_occupied.wait(timeout=2.0)

    xccl_meta = WeightUpdateMeta(
        type="xccl",
        nccl_master_address="127.0.0.1",
        nccl_master_port=29501,
        nccl_group_name="test_group",
    )
    disk_meta = WeightUpdateMeta(type="disk", path="/tmp/unused")

    try:
        with (
            mock.patch(
                "areal.infra.remote_inf_engine._init_weights_update_group_remote",
                return_value=None,
            ) as mock_init,
            mock.patch(
                "areal.infra.remote_inf_engine._update_weights_from_distributed",
                return_value=None,
            ) as mock_xccl,
            mock.patch(
                "areal.infra.remote_inf_engine._update_weights_from_disk",
                return_value=0.01,
            ) as mock_disk,
        ):
            assert (
                engine.init_weights_update_group(xccl_meta).result(timeout=0.5) is None
            )
            assert (
                engine.update_weights_from_distributed(xccl_meta, []).result(
                    timeout=0.5
                )
                is None
            )
            assert engine.update_weights_from_disk(disk_meta).result(
                timeout=0.5
            ) == pytest.approx(0.01)
            mock_init.assert_called_once()
            mock_xccl.assert_called_once()
            mock_disk.assert_called_once()
    finally:
        release_blockers.set()
        for fut in blocker_futs:
            fut.result(timeout=2.0)


def test_control_callbacks_remain_serialized_on_single_loop_thread():
    """Verify control endpoints never overlap and async control calls share one loop thread."""
    controller = RolloutController(
        inf_engine=_DummyInfEngine,
        config=_make_controller_config(),
        scheduler=_DummyScheduler(),
    )
    controller._start_callback_server()

    state_lock = threading.Lock()
    active_control = 0
    max_active_control = 0
    async_loop_threads: list[int] = []

    def _enter(record_async_thread: bool) -> None:
        nonlocal active_control, max_active_control
        with state_lock:
            active_control += 1
            max_active_control = max(max_active_control, active_control)
            if record_async_thread:
                async_loop_threads.append(threading.get_ident())

    def _exit() -> None:
        nonlocal active_control
        with state_lock:
            active_control -= 1

    async def _fake_async_ctrl(*_args, **_kwargs):
        _enter(record_async_thread=True)
        try:
            await asyncio.sleep(0.04)
        finally:
            _exit()

    def _fake_sync_ctrl(*_args, **_kwargs):
        _enter(record_async_thread=False)
        try:
            time.sleep(0.04)
        finally:
            _exit()

    try:
        with (
            mock.patch.object(
                controller, "pause_generation", side_effect=_fake_async_ctrl
            ),
            mock.patch.object(
                controller,
                "update_weights_from_distributed",
                side_effect=_fake_async_ctrl,
            ),
            mock.patch.object(
                controller, "continue_generation", side_effect=_fake_async_ctrl
            ),
            mock.patch.object(controller, "offload", side_effect=_fake_sync_ctrl),
        ):
            base_url = f"http://{controller.callback_addr}"
            requests_to_send = [
                (f"{base_url}/callback/pause_generation", {}),
                (f"{base_url}/callback/update_weights_xccl", _xccl_payload()),
                (f"{base_url}/callback/continue_generation", {}),
                (f"{base_url}/callback/offload", {"tags": ["weights"]}),
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(requests.post, url, json=payload, timeout=5.0)
                    for url, payload in requests_to_send
                ]
                for fut in futs:
                    resp = fut.result(timeout=5.0)
                    assert resp.status_code == 200

        assert max_active_control == 1
        assert len(async_loop_threads) == 3
        assert len(set(async_loop_threads)) == 1
    finally:
        controller._stop_callback_server()
