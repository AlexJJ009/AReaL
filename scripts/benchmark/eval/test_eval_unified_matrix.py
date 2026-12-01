"""Unit tests for V2 8-GPU unified evaluator (LB proxy, payload normalization, co-location)."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.benchmark.eval import eval_unified_matrix as ev


def test_rewrite_chat_payload_injects_non_thinking_and_defaults():
    body = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": "hi"}],
    }
    out = ev.rewrite_chat_payload(body)
    assert out["chat_template_kwargs"] == {"enable_thinking": False}
    assert out["max_tokens"] == 4096
    assert out["temperature"] == 0.0
    # Original dict is not mutated
    assert "chat_template_kwargs" not in body


def test_rewrite_chat_payload_preserves_explicit_caller_fields():
    body = {
        "model": "m",
        "messages": [],
        "max_tokens": 512,
        "temperature": 0.7,
        "chat_template_kwargs": {"enable_thinking": True, "foo": "bar"},
    }
    out = ev.rewrite_chat_payload(body)
    assert out["max_tokens"] == 512
    assert out["temperature"] == 0.7
    assert out["chat_template_kwargs"] == {"enable_thinking": True, "foo": "bar"}


def test_weighted_backend_pool_balances_by_weight():
    pool = ev.WeightedBackendPool(
        [
            {"name": "gpu0", "url": "http://127.0.0.1:23000", "weight": 16},
            {"name": "gpu2", "url": "http://127.0.0.1:30010", "weight": 32},
            {"name": "gpu3", "url": "http://127.0.0.1:30020", "weight": 32},
        ]
    )
    # Acquire 5 concurrent requests: ratios should keep weight=32 backends getting 2x weight=16
    acquired = [pool.acquire() for _ in range(5)]
    counts = {}
    for ep in acquired:
        counts[ep["name"]] = counts.get(ep["name"], 0) + 1
    assert counts["gpu0"] == 1
    assert counts["gpu2"] == 2
    assert counts["gpu3"] == 2
    for ep in acquired:
        pool.release(ep, latency_s=0.1, completion_tokens=50)
    stats = {s["name"]: s for s in pool.stats()}
    assert stats["gpu2"]["requests"] == 2
    assert stats["gpu2"]["avg_comp_tokens"] == 50.0


def test_plan_policy_colocation_packs_6_checkpoints_on_2_gpus():
    ckpts = [{"name": f"c{i}", "priority": 0} for i in range(8)]
    waves = ev.plan_policy_colocation(
        ckpts, policy_gpus=[6, 7], max_per_gpu=3, base_port=22000
    )
    assert len(waves) == 2
    # Wave 1: 6 checkpoints -> 3 on GPU 6, 3 on GPU 7, mem=0.27
    assert len(waves[0]) == 6
    g6 = [p for p in waves[0] if p["gpu"] == 6]
    g7 = [p for p in waves[0] if p["gpu"] == 7]
    assert len(g6) == 3 and len(g7) == 3
    assert [p["port"] for p in g6] == [22060, 22061, 22062]
    assert [p["port"] for p in g7] == [22070, 22071, 22072]
    assert all(p["mem_fraction"] == 0.27 for p in waves[0])
    # Wave 2: remaining 2 checkpoints -> 1 on GPU 6, 1 on GPU 7, mem=0.80
    assert len(waves[1]) == 2
    assert all(p["mem_fraction"] == 0.80 for p in waves[1])


def test_filter_nb_checkpoints_by_priority():
    ckpts = [
        {"name": "base", "priority": 0},
        {"name": "r-s120", "priority": 0},
        {"name": "a1-s120", "priority": 1},
        {"name": "a1-s110", "priority": 2},
    ]
    assert [c["name"] for c in ev.filter_nb_checkpoints(ckpts, max_priority=1)] == [
        "base",
        "r-s120",
        "a1-s120",
    ]
    assert len(ev.filter_nb_checkpoints(ckpts, max_priority=2)) == 4


def test_ensure_gpus_clean_refuses_protected_gpus():
    with pytest.raises(RuntimeError, match="protected GPU 0"):
        ev.ensure_gpus_clean([0, 2], allow_kill=True)
    with pytest.raises(RuntimeError, match="protected GPU 1"):
        ev.ensure_gpus_clean([1], allow_kill=False)


def test_local_27b_lb_proxy_roundtrip_and_rewrite():
    received: list[tuple[str, dict]] = []

    class DummyBackend(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            received.append((self.headers.get("Authorization", ""), body))
            resp = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"completion_tokens": 12},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), DummyBackend)
    backend_port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    proxy = ev.Local27BLBProxy(
        backends=[
            {
                "name": "dummy-27b",
                "url": f"http://127.0.0.1:{backend_port}",
                "key": "SECRET_KEY",
                "weight": 32,
            }
        ],
        port=0,
        force_disable_thinking=True,
        default_max_tokens=4096,
        default_temperature=0.0,
    )
    proxy.start()
    try:
        req = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "Qwen/Qwen3.8-27B-FP8",
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer CALLER_KEY",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["choices"][0]["message"]["content"] == "ok"

        assert len(received) == 1
        auth_hdr, sent_body = received[0]
        assert auth_hdr == "Bearer SECRET_KEY"
        assert sent_body["chat_template_kwargs"] == {"enable_thinking": False}
        assert sent_body["max_tokens"] == 4096
        assert sent_body["temperature"] == 0.0
        stats = proxy.pool.stats()
        assert stats[0]["requests"] == 1
        assert stats[0]["avg_comp_tokens"] == 12.0
    finally:
        proxy.stop()
        srv.shutdown()
        srv.server_close()


def test_resolve_nb_output_paths_separates_ms50_and_ms200():
    nb200, sum200 = ev.resolve_nb_output_paths(200)
    assert nb200 == ev.OUT_ROOT / "noisebench-ms200"
    assert sum200 == ev.OUT_ROOT / "SUMMARY-ms200.md"

    nb50, sum50 = ev.resolve_nb_output_paths(50)
    assert nb50 == ev.OUT_ROOT / "noisebench"
    assert sum50 == ev.OUT_ROOT / "SUMMARY.md"

    nb_custom, sum_custom = ev.resolve_nb_output_paths(
        200, nb_subdir="noisebench-custom", summary_name="CUSTOM.md"
    )
    assert nb_custom == ev.OUT_ROOT / "noisebench-custom"
    assert sum_custom == ev.OUT_ROOT / "CUSTOM.md"
