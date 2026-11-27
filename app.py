"""MMA Finance - API + site (FastAPI)."""
import os
import time

import pandas as pd
import yfinance as yf
from anthropic import Anthropic
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-fable-5-2")
TICKERS = [t.strip().upper() for t in os.getenv("TICKERS", "AAPL,MSFT,NVDA,TSLA,AMZN").split(",") if t.strip()]
app = FastAPI(title="MMA Finance")
_cache = {}

SYSTEM = (
    "Você é o MMA, assistente de análise de ações dos EUA do site MMA Finance. "
    "Responda em português do Brasil, de forma clara e curta, usando os dados fornecidos. "
    "Explique indicadores (RSI, médias móveis) de forma simples. "
    "Você não dá recomendação de investimento: a decisão final é sempre do usuário."
)


def cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def calc_rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).rolling(n).mean()
    down = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / down)


def clean(series):
    return [None if pd.isna(v) else round(float(v), 2) for v in series]


def load(ticker, period="6mo"):
    def fn():
        df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
        if df.empty:
            raise HTTPException(404, f"Sem dados para {ticker}")
        c = df["Close"]
        s20, s50, r = c.rolling(20).mean(), c.rolling(50).mean(), calc_rsi(c)
        prev = c.iloc[-2] if len(c) > 1 else c.iloc[-1]
        return {
            "ticker": ticker,
            "dates": [d.strftime("%Y-%m-%d") for d in df.index],
            "close": clean(c), "sma20": clean(s20), "sma50": clean(s50),
            "price": round(float(c.iloc[-1]), 2),
            "change_pct": round(float((c.iloc[-1] / prev - 1) * 100), 2),
            "rsi": None if pd.isna(r.iloc[-1]) else round(float(r.iloc[-1]), 1),
        }
    return cached((ticker, period), 300, fn)


def watch():
    out = []
    for t in TICKERS:
        try:
            d = load(t)
            out.append({k: d[k] for k in ("ticker", "price", "change_pct", "rsi")})
        except Exception:
            pass
    return out


def ctx():
    return "Dados atuais (preço, variação do dia, RSI): " + "; ".join(
        f"{w['ticker']} ${w['price']} {w['change_pct']:+}% RSI {w['rsi']}" for w in watch()
    )


def ask(system, messages):
    try:
        r = Anthropic().messages.create(model=MODEL, max_tokens=1200, system=system, messages=messages)
        return "".join(b.text for b in r.content if b.type == "text")
    except Exception as e:
        raise HTTPException(500, f"Erro na IA: {e}")


class Chat(BaseModel):
    messages: list[dict]


@app.get("/api/stock/{ticker}")
def stock(ticker: str, period: str = "6mo"):
    if period not in {"1mo", "3mo", "6mo", "1y", "2y"}:
        period = "6mo"
    return load(ticker.upper(), period)


@app.get("/api/watchlist")
def watchlist():
    return watch()


@app.post("/api/chat")
def chat(body: Chat):
    msgs = [m for m in body.messages[-12:]
            if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    if not msgs:
        raise HTTPException(400, "Mensagem vazia")
    return {"reply": ask(SYSTEM + "\n" + ctx(), msgs)}


@app.get("/api/report")
def report():
    w = watch()
    if not w:
        raise HTTPException(502, "Sem dados de mercado agora")
    prompt = (ctx() + "\nFaça um resumo do mercado em até 5 linhas e diga, para cada ação, "
              "se merece atenção alta, média ou baixa hoje e por quê.")
    summary = ask(SYSTEM, [{"role": "user", "content": prompt}])
    return {
        "best": max(w, key=lambda x: x["change_pct"]),
        "worst": min(w, key=lambda x: x["change_pct"]),
        "watchlist": w,
        "summary": summary,
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
