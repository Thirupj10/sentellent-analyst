import json
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from app.core.config import settings

_embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
_tagger_llm = ChatOpenAI(model=settings.chat_model, api_key=settings.openai_api_key, temperature=0)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str) -> list[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start = end - CHUNK_OVERLAP
    return chunks


async def embed_texts(texts: list[str]) -> list[list[float]]:
    # single batched API call, not one call per chunk
    return await _embeddings.aembed_documents(texts)


TAG_PROMPT = """You are tagging a financial news snippet for its impact on ONE specific stock.
Stock: {name} ({ticker})
Article: {text}

Return ONLY compact JSON with exactly these keys:
{{"sentiment": "positive"|"negative"|"neutral", "impact": "low"|"medium"|"high", "event_tags": [short strings, e.g. "earnings_beat","rising_debt","management_change"], "rising_debt_flag": true|false}}
"""


async def tag_article_for_stock(text: str, stock_name: str, ticker: str) -> dict:
    prompt = TAG_PROMPT.format(name=stock_name, ticker=ticker, text=text[:2000])
    resp = await _tagger_llm.ainvoke(prompt)
    try:
        data = json.loads(resp.content)
        return {
            "sentiment": data.get("sentiment", "neutral"),
            "impact": data.get("impact", "low"),
            "event_tags": data.get("event_tags", []),
            "rising_debt_flag": bool(data.get("rising_debt_flag", False)),
        }
    except (json.JSONDecodeError, AttributeError):
        return {"sentiment": "neutral", "impact": "low", "event_tags": [], "rising_debt_flag": False}
