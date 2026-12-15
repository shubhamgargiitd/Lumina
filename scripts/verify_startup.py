"""Exercise the real CLI using a fresh gallery, observe its process tree and enforce timeouts."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import ctypes
from ctypes import wintypes


def process_inventory():
    """Map live PIDs to parent PIDs and executable names."""
    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                    ("name", wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    entry = Entry()
    entry.size = ctypes.sizeof(entry)
    processes = {}
    try:
        valid = kernel.Process32FirstW(wintypes.HANDLE(handle), ctypes.byref(entry))
        while valid:
            processes[entry.pid] = (entry.parent, entry.name)
            valid = kernel.Process32NextW(wintypes.HANDLE(handle), ctypes.byref(entry))
    finally:
        kernel.CloseHandle(wintypes.HANDLE(handle))
    return processes


def process_tree(parent, inventory=None):
    children = {}
    for pid, (ppid, _) in (process_inventory() if inventory is None else inventory).items():
        children.setdefault(ppid, []).append(pid)
    pending = [parent]
    descendants = set()
    while pending:
        for child in children.get(pending.pop(), []):
            if child not in descendants:
                descendants.add(child)
                pending.append(child)
    return descendants


def surviving_processes(pids, timeout=5):
    tracked = set(pids)
    deadline = time.monotonic() + timeout
    while True:
        alive = tracked.intersection(process_inventory())
        if not alive or time.monotonic() >= deadline:
            return sorted(alive)
        time.sleep(.1)


def main():
    with tempfile.TemporaryDirectory() as temp:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        cfg = Path(temp) / "config.yaml"
        from shutil import copyfile
        copyfile("backend/config.yaml", cfg)
        log = Path(temp) / "startup.log"
        observed = set()
        with log.open("w") as out:
            proc = subprocess.Popen([sys.executable, "-m", "backend.main", "--data-dir", temp,
                                     "--config", str(cfg), "--port", str(port),
                                     "--parent-pid", str(os.getpid())], stdout=out, stderr=out)
            try:
                deadline = time.monotonic() + 45
                last = None
                while time.monotonic() < deadline and proc.poll() is None:
                    observed.update(process_tree(proc.pid))
                    try:
                        with urlopen(url + "/health", timeout=1) as response:
                            health = json.load(response)
                        break
                    except OSError as exc:
                        last = exc
                        time.sleep(.4)
                else:
                    raise RuntimeError(f"Health failed: {last}; exit={proc.poll()}")
                print("/health", health)
                assert health["db_ready"] and health["hardware"]["onnx_provider"]
                observed.update(process_tree(proc.pid))
                with urlopen(Request(url + "/api/shutdown", method="POST", data=b""), timeout=5) as response:
                    print("/api/shutdown", response.status, json.load(response))
                assert proc.wait(15) == 0
                assert not process_tree(proc.pid)
            finally:
                if proc.poll() is None:
                    for child in process_tree(proc.pid):
                        try:
                            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                            kernel.OpenProcess.restype = wintypes.HANDLE
                            handle = kernel.OpenProcess(1, False, child)
                            if handle:
                                try:
                                    kernel.TerminateProcess(wintypes.HANDLE(handle), 1)
                                finally:
                                    kernel.CloseHandle(wintypes.HANDLE(handle))
                        except (PermissionError, ProcessLookupError):
                            pass
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(10)
                alive = surviving_processes(observed, timeout=8)
                print("Tracked descendants still running:", sorted(alive))
                assert not alive
                print(log.read_text(errors="replace")[-1600:])


if __name__ == "__main__":
    main()
