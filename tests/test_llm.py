"""GeminiClient：不連網，換掉 urlopen 檢查格式轉換、重試與限速。"""
import io
import json
import urllib.error

import pytest

from assistant import llm as llm_mod
from assistant.llm import GeminiClient, GeminiError


class FakeEmbedder:
    embed_model = "bge-m3"

    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def ok(message, usage=None):
    return Resp(json.dumps({"choices": [{"message": message}], "usage": usage or {}}).encode())


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b'{"error":"x"}'))


@pytest.fixture
def client(monkeypatch):
    sent, queue = [], []

    def fake_urlopen(req, timeout=None):
        assert isinstance(req.data, bytes), "送出的請求必須是 bytes（重試時也一樣）"
        sent.append({"body": json.loads(req.data), "auth": req.headers.get("Authorization")})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    waits = []
    # 明確指定不限速：測試不能受本機 .env（例如 GEMINI_MIN_INTERVAL=8）影響
    c = GeminiClient(embedder=FakeEmbedder(), api_key="k", model="gemini-test", sleep=waits.append,
                     min_interval=0, reasoning="low")
    return c, sent, queue, waits


def test_tool_call_arguments_are_parsed_to_dict(client):
    c, sent, queue, _ = client
    queue.append(ok({"content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "search_docs", "arguments": '{"query": "特休"}'}}]},
        {"prompt_tokens": 10, "completion_tokens": 3}))
    reply = c.chat([{"role": "user", "content": "特休幾天"}], tools=[{"type": "function", "function": {"name": "search_docs"}}])
    assert reply["tool_calls"] == [{"function": {"name": "search_docs", "arguments": {"query": "特休"}}}]
    assert reply["content"] == ""
    assert sent[0]["body"]["model"] == "gemini-test" and sent[0]["body"]["tools"]
    assert sent[0]["auth"] == "Bearer k"
    assert c.stats["prompt_tokens"] == 10


def test_json_mode_sets_response_format_and_strips_fence(client):
    c, sent, queue, _ = client
    queue.append(ok({"content": '```json\n{"type": "採購申請"}\n```'}))
    reply = c.chat([{"role": "user", "content": "x"}], json_mode=True)
    assert json.loads(reply["content"]) == {"type": "採購申請"}
    assert sent[0]["body"]["response_format"] == {"type": "json_object"}


def test_rate_limit_is_retried_and_counted(client):
    c, sent, queue, waits = client
    queue += [http_error(429), http_error(503), ok({"content": "好"})]
    assert c.chat([{"role": "user", "content": "x"}])["content"] == "好"
    assert len(sent) == 3 and c.stats["retries"] == 2 and len(waits) == 2


def test_client_error_is_not_retried(client):
    c, sent, queue, _ = client
    queue.append(http_error(400))
    with pytest.raises(GeminiError):
        c.chat([{"role": "user", "content": "x"}])
    assert len(sent) == 1


def test_embedding_stays_local(client):
    c, sent, _, _ = client
    assert c.embed(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert c.embed_model == "bge-m3" and sent == []


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(llm_mod, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        GeminiClient(embedder=FakeEmbedder())


def quota_429(quota_id, delay=None):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": quota_id, "quotaValue": "20",
                                "quotaDimensions": {"model": "gemini-test"}}]}]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay})
    body = json.dumps([{"error": {"code": 429, "message": "You exceeded your current quota", "details": details}}])
    return urllib.error.HTTPError("u", 429, "err", {}, io.BytesIO(body.encode()))


def test_daily_quota_fails_fast_without_retry(client):
    from assistant.llm import GeminiQuotaError
    c, sent, queue, waits = client
    queue.append(quota_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    with pytest.raises(GeminiQuotaError, match="今天的額度"):
        c.chat([{"role": "user", "content": "x"}])
    assert len(sent) == 1 and waits == []


def test_per_minute_quota_waits_for_server_suggested_delay(client):
    c, sent, queue, waits = client
    queue += [quota_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "33s"), ok({"content": "好"})]
    assert c.chat([{"role": "user", "content": "x"}])["content"] == "好"
    assert waits == [34.0]


def test_retry_resends_the_original_request(client):
    c, sent, queue, _ = client
    queue += [quota_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "1s"), ok({"content": "好"})]
    c.chat([{"role": "user", "content": "特休"}])
    assert sent[0]["body"] == sent[1]["body"]


def test_dotenv_strips_inline_comments(tmp_path, monkeypatch):
    from assistant import config
    env = tmp_path / ".env"
    env.write_text("GEMINI_MIN_INTERVAL=8     # 註解\nX_TEST_MODEL=\"m\"\n# 整行註解\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_MIN_INTERVAL", raising=False)
    monkeypatch.delenv("X_TEST_MODEL", raising=False)
    config.load_dotenv(env)
    import os
    assert os.environ["GEMINI_MIN_INTERVAL"] == "8" and os.environ["X_TEST_MODEL"] == "m"


class Lines(Resp):
    def __iter__(self):
        return iter(self.getvalue().splitlines(keepends=True))


def test_gemini_stream_parses_server_sent_events(client):
    c, sent, queue, _ = client
    events = ['data: {"choices":[{"delta":{"content":"滿 1 年"}}]}', "",
              'data: {"choices":[{"delta":{"content":"給 7 天"}}]}', "data: [DONE]"]
    queue.append(Lines("\n".join(events).encode()))
    assert list(c.chat_stream([{"role": "user", "content": "x"}])) == ["滿 1 年", "給 7 天"]
    assert sent[0]["body"]["stream"] is True


def test_ollama_stream_parses_json_lines(monkeypatch):
    from assistant.llm import OllamaClient
    body = "\n".join(json.dumps(d, ensure_ascii=False) for d in (
        {"message": {"content": "滿 1 年"}, "done": False}, {"message": {"content": "給 7 天"}, "done": False},
        {"message": {"content": ""}, "done": True})).encode()
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", lambda req, timeout=None: Lines(body))
    assert list(OllamaClient().chat_stream([{"role": "user", "content": "x"}])) == ["滿 1 年", "給 7 天"]


def test_min_interval_spaces_out_requests(client):
    c, sent, queue, waits = client
    c.min_interval = 8
    queue += [ok({"content": "a"}), ok({"content": "b"})]
    c.chat([{"role": "user", "content": "x"}])
    c.chat([{"role": "user", "content": "y"}])
    assert len(waits) == 1 and 7 < waits[0] <= 8          # 第二次請求前等到滿 8 秒
