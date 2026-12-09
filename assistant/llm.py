"""Ollama HTTP 客戶端。只用標準函式庫，測試時可以換成假的 client。"""
import json
import urllib.error
import urllib.request

from . import config


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url=config.OLLAMA_URL, embed_model=config.EMBED_MODEL,
                 chat_model=config.CHAT_MODEL, timeout=300):
        self.url, self.embed_model, self.chat_model, self.timeout = url.rstrip("/"), embed_model, chat_model, timeout
        self.query_prefix = config.EMBED_QUERY_PREFIX.get(embed_model.split(":")[0], "")

    def running(self):
        """目前載入中的模型（/api/ps）：用來記錄 embedding 模型實際佔用的顯示記憶體。"""
        req = urllib.request.Request(self.url + "/api/ps")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8")).get("models", [])
        except urllib.error.URLError as e:
            raise OllamaError(f"連不到 Ollama（{self.url}）：{e}") from e

    def _post(self, path, payload):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise OllamaError(f"連不到 Ollama（{self.url}）：{e}。請確認 Ollama 已啟動。") from e

    def embed(self, texts):
        """回傳 list[list[float]]。"""
        return self._post("/api/embed", {"model": self.embed_model, "input": list(texts)})["embeddings"]

    def chat(self, messages, tools=None, json_mode=False, temperature=0.1):
        """回傳 Ollama 的 message dict：{"role": "assistant", "content": ..., "tool_calls": [...]}。"""
        payload = {"model": self.chat_model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"
        return self._post("/api/chat", payload)["message"]

    def chat_stream(self, messages, temperature=0.1):
        """逐段產生回答文字（Ollama 的串流是一行一個 JSON）。"""
        payload = {"model": self.chat_model, "messages": messages, "stream": True, "options": {"temperature": temperature}}
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            r = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.URLError as e:
            raise OllamaError(f"連不到 Ollama（{self.url}）：{e}。請確認 Ollama 已啟動。") from e
        with r:
            for line in r:
                if not line.strip():
                    continue
                d = json.loads(line.decode("utf-8"))
                piece = (d.get("message") or {}).get("content", "")
                if piece:
                    yield piece
                if d.get("done"):
                    break


# ---------------------------------------------------------------------------- Gemini（雲端）
class GeminiError(RuntimeError):
    pass


class GeminiQuotaError(GeminiError):
    """每日額度用完：重試也沒用，要等額度恢復或換模型。"""


def parse_quota(body):
    """從 429 的回應抓出額度名稱、上限與建議等待秒數。回應可能是 dict 或包在 list 裡。"""
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    if isinstance(data, list):
        data = data[0] if data else {}
    err = data.get("error") if isinstance(data, dict) else None
    if not isinstance(err, dict):
        return {}
    out = {"message": (err.get("message") or "").split("\n")[0]}
    for d in err.get("details") or []:
        for v in d.get("violations") or []:
            out.setdefault("quota_id", v.get("quotaId", ""))
            out.setdefault("quota_value", v.get("quotaValue", ""))
            out.setdefault("model", (v.get("quotaDimensions") or {}).get("model", ""))
        delay = d.get("retryDelay")
        if delay:
            try:
                out["retry_delay"] = float(str(delay).rstrip("s"))
            except ValueError:
                pass
    return out


load_dotenv = config.load_dotenv


class GeminiClient:
    """只換「生成」：chat 走 Gemini 的 OpenAI 相容端點，embed 仍交給本地 Ollama（bge-m3），
    所以檢索結果和地端版完全相同，比較時只差在模型。

    - 回傳格式轉成和 OllamaClient 一樣（tool_calls 的 arguments 是 dict），Agent 不用改。
    - 不用 SDK：避免 SDK 在內部默默重試（拍照構圖助理踩過的 726 秒請求），逾時與重試都由這裡控制並計數。
    """
    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, embedder=None, model=None, api_key=None, url=config.GEMINI_URL,
                 timeout=60, max_retries=5, min_interval=config.GEMINI_MIN_INTERVAL,
                 reasoning=config.GEMINI_REASONING, sleep=None):
        import os
        import time
        load_dotenv()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise GeminiError("找不到 GEMINI_API_KEY（或 GOOGLE_API_KEY）。請設定環境變數，或寫在專案根目錄的 .env。")
        self.embedder = embedder if embedder is not None else OllamaClient()
        self.embed_model = getattr(self.embedder, "embed_model", "")
        self.chat_model = model or config.GEMINI_MODEL
        self.url, self.timeout, self.max_retries = url.rstrip("/"), timeout, max_retries
        self.min_interval, self.reasoning = min_interval, reasoning
        self._sleep, self._clock, self._last = sleep or time.sleep, time.monotonic, 0.0
        self.stats = {"requests": 0, "retries": 0, "wait_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    def embed(self, texts):
        return self.embedder.embed(texts)

    def _wait(self, seconds):
        self.stats["wait_s"] += seconds
        self._sleep(seconds)

    def _post(self, payload):
        with self._open(payload) as r:
            return json.loads(r.read().decode("utf-8"))

    def _open(self, payload):
        """送出請求並處理限速與重試，回傳已開啟的回應（一般或串流共用）。"""
        body = json.dumps(payload).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            gap = self.min_interval - (self._clock() - self._last)
            if gap > 0:
                self._wait(gap)
            self._last = self._clock()
            self.stats["requests"] += 1
            req = urllib.request.Request(self.url + "/chat/completions", data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", "replace")   # 不能覆蓋 body：重試時還要送出原本的請求
                quota = parse_quota(err_body) if e.code == 429 else {}
                if "PerDay" in quota.get("quota_id", ""):
                    raise GeminiQuotaError(
                        f"{quota.get('model') or self.chat_model} 今天的額度用完了（{quota['quota_id']}，"
                        f"上限 {quota.get('quota_value') or '?'} 次）。等額度恢復、改用其他模型（GEMINI_MODEL），或開啟付費方案。") from e
                if e.code not in self.RETRY_STATUS or attempt == self.max_retries:
                    raise GeminiError(f"Gemini 回傳 HTTP {e.code}：{quota.get('quota_id') or ''} {err_body[:800]}") from e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if quota.get("retry_delay"):          # 每分鐘額度：照伺服器建議的時間等，而不是盲目退避
                    delay = quota["retry_delay"] + 1
                elif retry_after and retry_after.isdigit():
                    delay = float(retry_after)
                else:
                    delay = min(60, 5 * 2 ** attempt)
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == self.max_retries:
                    raise GeminiError(f"連不到 Gemini：{e}") from e
                delay = min(60, 5 * 2 ** attempt)
            self.stats["retries"] += 1
            self._wait(delay)

    def chat(self, messages, tools=None, json_mode=False, temperature=0.1):
        payload = {"model": self.chat_model, "messages": messages, "temperature": temperature}
        if self.reasoning:
            payload["reasoning_effort"] = self.reasoning
        if tools:
            payload["tools"] = tools
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = self._post(payload)
        usage = data.get("usage") or {}
        self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
        self.stats["completion_tokens"] += usage.get("completion_tokens", 0)
        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {}
            calls.append({"function": {"name": c["function"]["name"], "arguments": args}})
        content = msg.get("content") or ""
        if json_mode:   # 有時會包在 ```json ... ``` 裡
            content = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return {"role": "assistant", "content": content, "tool_calls": calls}

    def chat_stream(self, messages, temperature=0.1):
        """OpenAI 相容的串流：Server-Sent Events，每行 data: {...}，最後是 data: [DONE]。"""
        payload = {"model": self.chat_model, "messages": messages, "temperature": temperature, "stream": True}
        if self.reasoning:
            payload["reasoning_effort"] = self.reasoning
        with self._open(payload) as r:
            for raw in r:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                d = json.loads(data)
                for ch in d.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        yield piece


def make_client():
    """依 LLM_PROVIDER 建立生成模型的 client。"""
    if config.LLM_PROVIDER == "gemini":
        return GeminiClient()
    return OllamaClient()
