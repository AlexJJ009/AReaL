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


def test_interleave_wave_jobs_cross_user_and_lpt_order(monkeypatch):
    monkeypatch.setattr(ev, "is_tau2_done", lambda *args, **kwargs: True)
    monkeypatch.setattr(ev, "is_nb_done", lambda *args, **kwargs: False)
    placements = [
        {"ckpt": {"name": "c0"}, "gpu": 4, "slot": 0, "port": 22040},
        {"ckpt": {"name": "c1"}, "gpu": 5, "slot": 0, "port": 22050},
    ]
    jobs = ev.interleave_wave_jobs(placements, nb_trials=1)
    assert len(jobs) == 2 * 3 * 2 * len(ev.NB_CONDITIONS)

    # First 6 jobs: all 3 users x both checkpoints, all starting with slowest retail/user_cognition
    first6 = [(pl["ckpt"]["name"], u, dom, cond[0]) for pl, u, dom, cond in jobs[:6]]
    assert first6 == [
        ("c0", "qwen38-27b", "retail", "user_cognition"),
        ("c0", "qwen35-4b", "retail", "user_cognition"),
        ("c0", "qwen3-4b", "retail", "user_cognition"),
        ("c1", "qwen38-27b", "retail", "user_cognition"),
        ("c1", "qwen35-4b", "retail", "user_cognition"),
        ("c1", "qwen3-4b", "retail", "user_cognition"),
    ]
    # Next 6 jobs: retail/user_boundary across all 3 users x both checkpoints
    next6 = [(dom, cond[0]) for _, _, dom, cond in jobs[6:12]]
    assert all(x == ("retail", "user_boundary") for x in next6)
    # Last 6 jobs: fastest airline/clean
    last6 = [(dom, cond[0]) for _, _, dom, cond in jobs[-6:]]
    assert all(x == ("airline", "clean") for x in last6)


def test_write_nb_models_yaml_supports_4b_proxy_endpoints(tmp_path):
    default_cfg = tmp_path / "default.yaml"
    ev.write_nb_models_yaml(
        default_cfg, "ckpt-a", 22040, "http://127.0.0.1:30099", "GW_SECRET"
    )
    txt = default_cfg.read_text()
    assert f"base_url: {ev.LOCAL_35_4B_URL}/v1/chat/completions" in txt
    assert f"base_url: {ev.LOCAL_3_4B_URL}/v1/chat/completions" in txt
    assert 'Authorization: "Bearer GW_SECRET"' in txt

    proxy_cfg = tmp_path / "proxy.yaml"
    ev.write_nb_models_yaml(
        proxy_cfg,
        "ckpt-a",
        22040,
        "http://127.0.0.1:30099",
        "GW_SECRET",
        user_35_4b_url="http://127.0.0.1:30098",
        user_3_4b_url="http://127.0.0.1:30097",
        user_35_4b_key="EMPTY",
        user_3_4b_key="EMPTY",
    )
    ptxt = proxy_cfg.read_text()
    assert "base_url: http://127.0.0.1:30098/v1/chat/completions" in ptxt
    assert "base_url: http://127.0.0.1:30097/v1/chat/completions" in ptxt
    assert "GW_SECRET" not in ptxt


def test_discover_checkpoints_includes_w20_best_and_latest(tmp_path, monkeypatch):
    study = tmp_path / "ppo-runs/user-aware-ppo"
    for rel in (
        "retail-m2-uacritic-highsr-w20/checkpoints/root/exp/run/default/epoch15epochstep4globalstep79",
        "retail-m2-uacritic-highsr-w20/checkpoints/root/exp/run/default/epoch23epochstep4globalstep119",
        "retail-plain-ppo/checkpoints/root/exp/run/default/epoch15epochstep4globalstep79",
        "retail-plain-ppo/checkpoints/root/exp/run/default/epoch23epochstep4globalstep119",
    ):
        d = study / rel
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")

    monkeypatch.setattr(ev, "D", tmp_path)
    ckpts = {
        c["name"]: c
        for c in ev.discover_checkpoints(
            ckpt_prefixes=["retail-m2-uacritic-highsr-w20", "retail-plain-ppo"]
        )
    }
    assert "retail-m2-uacritic-highsr-w20-step80" in ckpts
    assert "retail-m2-uacritic-highsr-w20-step120" in ckpts
    assert ckpts["retail-m2-uacritic-highsr-w20-step80"]["priority"] == 0
    assert ckpts["retail-m2-uacritic-highsr-w20-step120"]["priority"] == 0
    assert "retail-plain-ppo-step80" not in ckpts
    assert "retail-plain-ppo-step120" in ckpts


def test_run_phase_b_v2_rejects_overlapping_gpus(monkeypatch):
    monkeypatch.setattr(
        ev,
        "discover_checkpoints",
        lambda ckpt_prefixes=None: [{"name": "c0", "priority": 0}],
    )
    monkeypatch.setattr(
        ev,
        "pending_work",
        lambda ckpt, nb_trials: ([], [("qwen38-27b", "retail", ev.NB_CONDITIONS[0])]),
    )
    with pytest.raises(ValueError, match="Overlapping GPU assignments"):
        ev.run_phase_b_v2(
            worker_id="w",
            gw_key="k",
            nb_trials=1,
            nb_conc=40,
            nb_global_parallel=18,
            extra_27b_max_bs=32,
            max_steps=200,
            nb_max_priority=1,
            extra_27b_gpus=[2, 3],
            extra_4b_user_gpus=[3],
            policy_gpus=[4, 5],
        )


def test_build_policy_server_cmd_qwen38_vs_areal():
    ckpt = {"name": "w20-s80", "sglang_model": "/models/w20-s80", "parser": "qwen"}
    cmd_0523 = ev.build_policy_server_cmd(
        ckpt,
        port=22040,
        mem_fraction=0.42,
        max_running_requests=128,
        hicache_size_gb=96,
        hicache_write_policy="write_back",
        sglang_stack="qwen38",
    )
    assert cmd_0523[0] == ev.QWEN38_PYTHON
    assert "--cuda-graph-max-bs-decode" in cmd_0523
    assert "--cuda-graph-max-bs" not in cmd_0523
    assert "--enable-hierarchical-cache" in cmd_0523
    assert cmd_0523[cmd_0523.index("--hicache-size") + 1] == "96"
    assert cmd_0523[cmd_0523.index("--hicache-write-policy") + 1] == "write_back"
    assert cmd_0523[cmd_0523.index("--hicache-mem-layout") + 1] == "page_first"
    assert cmd_0523[cmd_0523.index("--hicache-io-backend") + 1] == "kernel"

    cmd_areal = ev.build_policy_server_cmd(
        ckpt,
        port=22040,
        mem_fraction=0.42,
        max_running_requests=128,
        hicache_size_gb=0,
        sglang_stack="areal",
    )
    assert cmd_areal[0] == ev.PYTHON
    assert "--cuda-graph-max-bs" in cmd_areal
    assert "--enable-hierarchical-cache" not in cmd_areal


def test_prefix_affinity_pins_multiturn_episode_and_spills_on_overload():
    turn1 = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "system", "content": "Task 42: return sweater"},
            {"role": "user", "content": "Hi, how can I help?"},
        ],
    }
    turn3 = {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "system", "content": "Task 42: return sweater"},
            {"role": "user", "content": "Hi, how can I help?"},
            {"role": "assistant", "content": "I want to return order #123"},
            {"role": "user", "content": "What is your email?"},
        ],
    }
    k1 = ev.extract_prefix_affinity_key(turn1)
    k3 = ev.extract_prefix_affinity_key(turn3)
    assert k1 is not None and k1 == k3

    pool = ev.WeightedBackendPool(
        [
            {"name": "gpu0", "url": "http://127.0.0.1:23000", "weight": 32},
            {"name": "gpu2", "url": "http://127.0.0.1:30010", "weight": 32},
        ],
        affinity_slack=0.25,
    )
    ep1 = pool.acquire(affinity_key=k1)
    pool.release(ep1)
    ep2 = pool.acquire(affinity_key=k3)
    assert ep2["name"] == ep1["name"]
    pool.release(ep2)

    # Overload preferred backend (calls 1..9 keep inflight <= 8/32 = 0.25; call 10 sees 9/32 > 0.25 -> spills over)
    held = [pool.acquire(affinity_key=k1) for _ in range(10)]
    assert all(ep["name"] == ep1["name"] for ep in held[:9])
    assert held[9]["name"] != ep1["name"]
    for ep in held:
        pool.release(ep)
    stats = {s["name"]: s for s in pool.stats()}
    assert stats[ep1["name"]]["affinity_hits"] >= 2
