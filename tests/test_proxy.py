"""The local proxy forwards only inference messages and closes timed-out requests."""
import asyncio
import json
import os
import sys
import tempfile
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, ".")

with tempfile.TemporaryDirectory(prefix="pc-proxy-") as data:
    os.environ.update(PEAKCUT_DATA=data, PEAKCUT_PROXY_AI_URL="https://inference.example.test/v1",
                      PEAKCUT_PROXY_AI_MODEL="vision-model", PEAKCUT_PROXY_AI_KEY="", PEAKCUT_PROXY_AI_KEY_FILE="")
    from studio import proxy

    requests = []
    endpoint = "/v1/chat/completions"

    def answer(request):
        data = json.loads(request.content)
        requests.append(data)
        if data["stream"]:
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hello","tool_calls":[{}]}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}],
                                        "usage": {"prompt_tokens": 15, "completion_tokens": 1}})

    real_client = httpx.AsyncClient

    def fake_client(handler):
        return lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)

    with TestClient(proxy.app) as client:
        body = {"messages": [{"role": "user", "content": "Say hello"}]}
        with patch.object(proxy.httpx, "AsyncClient", fake_client(answer)):
            assert client.post(endpoint, json={**body, "tools": [{"type": "function"}]}).status_code == 400
            assert not requests
            print("PASS tool requests are rejected before they reach the inference service")
            result = client.post(endpoint, json=body)
            assert result.status_code == 200 and result.json()["usage"]["total_tokens"] == 16
            assert requests[-1]["model"] == "vision-model" and "tools" not in requests[-1]
            print("PASS generic requests use the configured inference model")
            result = client.post(endpoint, json={**body, "stream": True})
            assert "[DONE]" in result.text and "hello" in result.text and "tool_calls" not in result.text
            print("PASS streaming answers contain text only")
            picture = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YQ=="}}
            result = client.post(endpoint, json={"messages": [{"role": "user", "content": [picture]}]})
            assert result.status_code == 200 and requests[-1]["messages"][0]["content"] == [picture]
            print("PASS inline images reach the inference model")
            picture["image_url"]["url"] = "https://example.test/picture.jpg"
            assert client.post(endpoint, json={"messages": [{"role": "user", "content": [picture]}]}).status_code == 400
            print("PASS remote image URLs are not sent to the inference model")

        async def slow(_):
            await asyncio.sleep(10)
            raise AssertionError("the request should have timed out")

        with patch.object(proxy.httpx, "AsyncClient", fake_client(slow)), patch.object(proxy, "INFERENCE_TIMEOUT", 0.05):
            assert client.post(endpoint, json=body).status_code == 504
            print("PASS requests that exceed the deadline return a timeout")
        with patch.object(proxy.httpx, "AsyncClient", fake_client(answer)):
            assert client.post(endpoint, json=body).status_code == 200
            print("PASS another request works after the timeout")
