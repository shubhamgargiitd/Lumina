import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"


if sys.platform == "win32":
    import asyncio
    import pytest
    from backend.tests.windows_offline import OfflinePolicy

    @pytest.fixture(scope="session", autouse=True)
    def local_event_loops():
        previous = asyncio.get_event_loop_policy()
        asyncio.set_event_loop_policy(OfflinePolicy())
        try:
            yield
        finally:
            asyncio.set_event_loop_policy(previous)
