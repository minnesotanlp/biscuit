"""Request limits cover individual/fan-out calls and release on cancellation."""
import asyncio

import pytest

from skydiscover.config import LLMModelConfig
from skydiscover.llm.base import LLMResponse
from skydiscover.llm.llm_pool import LLMPool, limit_model_requests


def test_fanout_limit_and_context_reset():
    active = peak = 0

    class Model:
        async def generate(self, *args, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0)
                return LLMResponse(text='ok')
            finally:
                active -= 1

    cfg = LLMModelConfig(name='fixture', init_client=lambda _: Model())
    pool = LLMPool([cfg, cfg])

    async def run():
        nonlocal peak
        with limit_model_requests(asyncio.Semaphore(1)):
            await asyncio.gather(pool.generate_all('test', []), pool.generate('test', []))
        assert peak == 1 and active == 0
        peak = 0
        await pool.generate_all('test', [])
        assert peak == 2 and active == 0

    asyncio.run(run())


def test_cancelled_request_releases_capacity():
    async def run():
        entered = asyncio.Event()

        class Model:
            async def generate(self, system, *args, **kwargs):
                if system == 'block':
                    entered.set()
                    await asyncio.Event().wait()
                return LLMResponse(text='ok')

        cfg = LLMModelConfig(name='fixture', init_client=lambda _: Model())
        pool = LLMPool([cfg])
        with limit_model_requests(asyncio.Semaphore(1)):
            blocked = asyncio.create_task(pool.generate('block', []))
            await entered.wait()
            blocked.cancel()
            with pytest.raises(asyncio.CancelledError):
                await blocked
            result = await asyncio.wait_for(pool.generate('next', []), 1)
            assert result.text == 'ok'

    asyncio.run(run())
