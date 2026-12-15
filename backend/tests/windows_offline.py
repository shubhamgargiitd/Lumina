"""Test event loop policy for Windows hosts where localhost TCP socketpair is unavailable."""
import asyncio
import _winapi
import threading
from asyncio.windows_utils import PipeHandle, pipe


class OfflineLoop(asyncio.ProactorEventLoop):
    # Starlette runs its TestClient loop on a background thread. Use a local
    # pipe for cross-thread callbacks, leaving network access out of ASGI tests.
    def _make_self_pipe(self):
        reader, writer = pipe(overlapped=(True, False))
        self._ssock = PipeHandle(reader)
        self._csock = PipeHandle(writer)
        self._internal_fds += 1

    def _write_to_self(self):
        if self._csock is not None:
            _winapi.WriteFile(self._csock.fileno(), b"x")


class OfflinePolicy(asyncio.WindowsProactorEventLoopPolicy):
    def new_event_loop(self):
        if threading.current_thread() is threading.main_thread():
            return super().new_event_loop()
        return OfflineLoop()

