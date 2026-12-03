import asyncio
import json

import httpx

from scripts import build_benchmark_tasks as B

PAGE = "Security deposit deductions are limited by statute and must be itemized. " * 40
ENTRY = {"id": "t1", "queries": ["deposit deductions"], "background_sources": [
    {"url": "https://a.example/law", "title": "Deposit law", "query": "security deposit deductions"},
    {"url": "https://b.example/gone", "title": "Gone", "query": "security deposit deductions"}]}


def transport(calls):
    def handle(request):
        calls.append(json.loads(request.content))
        assert request.headers["Authorization"] == "Bearer tvly-test"
        return httpx.Response(200, json={"results": [{"url": "https://a.example/law", "raw_content": PAGE}],
                                         "failed_results": [{"url": "https://b.example/gone", "error": "404"}]})
    return httpx.MockTransport(handle)


def run(cache, calls):
    async def go():
        async with httpx.AsyncClient(transport=transport(calls)) as client:
            return await B.background_for(ENTRY, client, "tvly-test", cache)
    return asyncio.run(go())


def test_background_is_refetched_by_url_and_cut_to_matching_passages(tmp_path):
    calls = []
    kept, missing = run(tmp_path, calls)
    assert calls == [{"urls": ["https://a.example/law", "https://b.example/gone"], "extract_depth": "advanced"}]
    assert [k["url"] for k in kept] == ["https://a.example/law"] and kept[0]["title"] == "Deposit law"
    assert 300 <= len(kept[0]["text"]) <= len(PAGE) and "deposit" in kept[0]["text"]
    assert missing == ["https://b.example/gone"]


def test_fetched_pages_are_cached(tmp_path):
    calls = []
    first = run(tmp_path, calls)
    assert run(tmp_path, calls) == first and len(calls) == 1
