"""集中設定。可用環境變數覆寫，方便換模型或換資料路徑。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path=ROOT / ".env"):
    """讀取專案根目錄的 .env，只補上還沒設定的環境變數（指令列設定的優先）。
    要在讀取下面的設定之前執行，.env 裡的 GEMINI_MODEL 等設定才會生效。"""
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split(" #")[0].split("\t#")[0].strip().strip('"').strip("'")   # 去掉行尾註解
        os.environ.setdefault(k.strip(), v)


load_dotenv()
DOCS_DIR = Path(os.getenv("ASSISTANT_DOCS_DIR", ROOT / "data" / "docs"))
INDEX_DIR = Path(os.getenv("ASSISTANT_INDEX_DIR", ROOT / "data" / "index"))
DB_PATH = Path(os.getenv("ASSISTANT_DB_PATH", ROOT / "data" / "app.db"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
# 查詢端的前綴：依各模型官方建議的用法（文件端都不加）。bge-m3 不需要前綴。
EMBED_QUERY_PREFIX = {
    "qwen3-embedding": "Instruct: Given a question, retrieve passages that answer the question\nQuery: ",
    "snowflake-arctic-embed2": "query: ",
}
RRF_K = 60                # RRF 的 k：越大，前幾名和後面名次的分數差距越小
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")

# 生成模型的來源：ollama（地端，預設）或 gemini（雲端，只換生成模型，embedding 仍用本地 bge-m3）
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_URL = os.getenv("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
GEMINI_REASONING = os.getenv("GEMINI_REASONING", "low")   # minimal／low／medium／high；空字串＝不指定
GEMINI_MIN_INTERVAL = float(os.getenv("GEMINI_MIN_INTERVAL", "0"))  # 兩次請求最少間隔幾秒（免費額度的每分鐘上限）

CHUNK_SIZE = 200          # 檢索用的小塊最多幾個字：文件先依「## 小節」切，再依句子邊界切
CHUNK_OVERLAP = 1         # 相鄰小塊重疊幾個句子（避免一句話被切斷後失去上下文）
SEMANTIC_BREAKPOINT_PCT = 95  # 語意切塊（只用於比較）：相鄰句子距離超過全語料第 95 百分位才斷開
TOP_K = 4                 # 送進 LLM 的小節數
CANDIDATES = 20           # 混合檢索先取幾個候選，再交給 reranker（若有開）
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# 角色。文件的 front matter 用 access 標註哪些角色看得到：all（所有人）、qa,rd、rd…；admin 看得到全部。
ROLES = ["employee", "qa", "rd", "admin"]
ROLE_NAMES = {"employee": "一般員工", "qa": "品保", "rd": "研發", "admin": "管理者"}

# 簽核規則（與 POL-002 文件一致，但「由程式決定」，不交給模型判斷）
APPROVAL_RULES = [            # (金額下限, 簽核鏈)
    (300_000, ["直屬主管", "處長", "總經理"]),
    (50_000, ["直屬主管", "處長"]),
    (0, ["直屬主管"]),
]
TICKET_TYPES = ["採購申請", "測試工單", "請假申請", "加班申請", "IT 服務工單"]


from dataclasses import dataclass  # noqa: E402


@dataclass
class Settings:
    """RAG 與 Agent 的開關；評估時用不同組合做消融比較。預設是目前最好的設定。"""
    mode: str = "hybrid"      # vector｜bm25｜hybrid（RRF 合併）
    entity: bool = True       # 問題提到產品型號時，只在該型號的文件裡找
    rerank: bool = False      # 交叉編碼器重排（需要 fastembed；第一次會下載約 1GB 模型）
    parent: bool = True       # 小塊檢索、回傳整個小節（small-to-big）
    agentic: bool = True      # 生成後檢查依據，不足就改寫查詢再檢索一次
    sanitize: bool = True     # 建索引時移除文件裡疑似指令的文字（間接 prompt injection）
    contextualize: bool = True  # 追問（「那 NX-210 呢？」）先改寫成獨立問題再檢索
    k: int = TOP_K

    def search_kwargs(self):
        return {"mode": self.mode, "entity": self.entity, "rerank": self.rerank,
                "parent": self.parent, "sanitize": self.sanitize, "k": self.k}
