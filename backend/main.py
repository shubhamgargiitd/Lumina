from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import uvicorn

from backend.api import create_app
from backend.services.diagnostics import install
from backend.config import (
    load_config,
    resolve_default_config_path,
    resolve_default_data_dir,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend.main")


def _is_parent_alive(parent_pid: int) -> bool:
    if sys.platform == "win32":
        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102
        kernel32 = ctypes.windll.kernel32
        from ctypes import wintypes
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
        if not handle:
            return False
        try:
            res = kernel32.WaitForSingleObject(handle, 0)
            return res == WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(parent_pid, 0)
        return True
    except OSError:
        return False


def _start_parent_watchdog(parent_pid: int, server: uvicorn.Server) -> None:
    def _watch() -> None:
        while True:
            if not _is_parent_alive(parent_pid):
                logger.info("Parent PID %d exited; stopping backend server.", parent_pid)
                server.should_exit = True
                # Uvicorn may still be inside event-loop startup or an extension.
                # The parent no longer exists to enforce its normal shutdown deadline.
                time.sleep(8)
                os._exit(0)
            time.sleep(1.0)

    t = threading.Thread(target=_watch, name="parent-watchdog", daemon=True)
    t.start()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Photo Gallery FastAPI server")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--parent-pid", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir or resolve_default_data_dir()
    handler = None
    try:
        handler = install(data_dir)
    except OSError:
        logger.warning("Local diagnostics unavailable")
    try:
        _serve(args, data_dir)
    except Exception:
        logger.exception("Server failed", extra={"catalog_event": "startup_failed"})
        raise
    finally:
        if handler:
            logging.getLogger("backend").removeHandler(handler)
            handler.close()


def _serve(args: argparse.Namespace, data_dir: Path) -> None:
    cfg_path = args.config or data_dir / "config.yaml"
    config = load_config(cfg_path if args.config or cfg_path.exists() else resolve_default_config_path())
    host = args.host or config.server.host
    port = args.port if args.port is not None else config.server.port

    server_ref: dict[str, Optional[uvicorn.Server]] = {"server": None}

    def trigger_shutdown() -> None:
        srv = server_ref["server"]
        if srv is not None:
            srv.should_exit = True

    app = create_app(config=config, data_dir=data_dir, shutdown_cb=trigger_shutdown,
                     config_path=cfg_path, defer_probe=bool(args.parent_pid))
    uv_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=False,
        timeout_graceful_shutdown=5,
    )
    server = uvicorn.Server(uv_config)
    server_ref["server"] = server

    if args.parent_pid:
        _start_parent_watchdog(args.parent_pid, server)

    orig_startup = server.startup

    async def _startup_and_announce(sockets=None):
        await orig_startup(sockets=sockets)
        if server.started:
            logger.info("Gallery ready", extra={"catalog_event": "ready"})
            bound_port = server.servers[0].sockets[0].getsockname()[1]
            print(f"READY http://{host}:{bound_port}", flush=True)

    server.startup = _startup_and_announce  # type: ignore[method-assign]
    server.run()
    logger.info("Gallery stopped", extra={"catalog_event": "shutdown"})


if __name__ == "__main__":
    main()
