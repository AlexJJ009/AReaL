# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# Adapted from sglang.srt.entrypoints.http_server.launch_server
# (SGLang commit pinned in this repo).
#
# AReaL additions are between # ---- BEGIN AREAL ---- / # ---- END AREAL ----
# markers. Everything else mirrors the upstream launch_server flow.
# ---------------------------------------------------------------------------

from __future__ import annotations

import inspect
import os
import sys


def _suppress_noisy_warnings() -> None:
    try:
        from sglang.srt.utils.common import suppress_noisy_warnings
    except ImportError:
        try:
            from sglang.srt.utils.log_utils import suppress_noisy_warnings
        except ImportError:
            return
    suppress_noisy_warnings()


def areal_launch_server(server_args) -> None:
    from sglang.srt.entrypoints import http_server
    from sglang.srt.entrypoints.engine import Engine, init_tokenizer_manager
    from sglang.srt.entrypoints.http_server import (
        _execute_server_warmup,
        _setup_and_run_http_server,
        app,
    )
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process

    # ---- BEGIN AREAL ----
    from areal.v2.inference_service.sglang.awex import (
        register_awex_endpoints,
    )
    from areal.v2.inference_service.sglang.rpc_proxy import RpcProxy
    from areal.v2.inference_service.sglang.scheduler import (
        areal_run_scheduler_process,
        create_result_ipc,
    )
    # ---- END AREAL ----

    # ---- BEGIN AREAL ----
    result_ipc = create_result_ipc()
    # ---- END AREAL ----

    reserve_http_socket = getattr(http_server, "_reserve_http_socket", None)
    setup_params = inspect.signature(_setup_and_run_http_server).parameters
    reserved_socket = (
        reserve_http_socket(server_args)
        if reserve_http_socket is not None and "reserved_socket" in setup_params
        else None
    )
    reserved_metrics_socket = None

    try:
        launch_result = Engine._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=init_tokenizer_manager,
            # ---- BEGIN AREAL ----
            run_scheduler_process_func=areal_run_scheduler_process,
            # ---- END AREAL ----
            run_detokenizer_process_func=run_detokenizer_process,
        )
        (
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result,
            subprocess_watchdog,
        ) = launch_result[:5]
        reserved_metrics_socket = getattr(
            scheduler_init_result, "reserved_metrics_socket", None
        )

        # ---- BEGIN AREAL ----
        if tokenizer_manager is None:
            return
        # ---- END AREAL ----

        # ---- BEGIN AREAL ----
        rpc_proxy = None
        if hasattr(port_args, "rpc_ipc_name"):
            rpc_proxy = RpcProxy(port_args, result_ipc)
            register_awex_endpoints(app, rpc_proxy)
        # ---- END AREAL ----

        setup_kwargs: dict = {"execute_warmup_func": _execute_server_warmup}
        if "reserved_socket" in setup_params:
            setup_kwargs["reserved_socket"] = reserved_socket
        if "reserved_metrics_socket" in setup_params:
            setup_kwargs["reserved_metrics_socket"] = reserved_metrics_socket

        try:
            _setup_and_run_http_server(
                server_args,
                tokenizer_manager,
                template_manager,
                port_args,
                scheduler_init_result.scheduler_infos,
                subprocess_watchdog,
                **setup_kwargs,
            )
        finally:
            # ---- BEGIN AREAL ----
            if rpc_proxy is not None:
                rpc_proxy.close()
            # ---- END AREAL ----
    finally:
        if reserved_socket is not None:
            reserved_socket.close()
        if reserved_metrics_socket is not None:
            reserved_metrics_socket.close()


if __name__ == "__main__":
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    _suppress_noisy_warnings()

    server_args = prepare_server_args(sys.argv[1:])
    if (
        hasattr(server_args, "admin_api_key")
        and not getattr(server_args, "admin_api_key", None)
        and os.environ.get("SGLANG_ADMIN_API_KEY")
    ):
        server_args.admin_api_key = os.environ["SGLANG_ADMIN_API_KEY"]

    try:
        areal_launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
