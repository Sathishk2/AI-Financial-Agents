import os
import json
import finnhub
from dotenv import load_dotenv
from phi.agent import Agent
from phi.model.openai import OpenAIChat

# Load environment variables
load_dotenv()

# Init Finnhub
finnhub_client = finnhub.Client(api_key=os.getenv("FINNHUB_API_KEY"))

# ----------- Tool Functions -----------

def get_stock_price(symbol: str):
    quote = finnhub_client.quote(symbol)
    return {
        "current_price": quote.get("c"),
        "high": quote.get("h"),
        "low": quote.get("l"),
        "open": quote.get("o"),
        "previous_close": quote.get("pc")
    }

def get_recommendations(symbol: str):
    recs = finnhub_client.recommendation_trends(symbol)
    return recs[0] if recs else {}

def get_fundamentals(symbol: str):
    profile = finnhub_client.company_profile2(symbol=symbol)
    metrics = finnhub_client.company_basic_financials(symbol, 'all')

    return {
        "name": profile.get("name"),
        "industry": profile.get("finnhubIndustry"),
        "market_cap": profile.get("marketCapitalization"),
        "pe_ratio": metrics.get("metric", {}).get("peBasicExclExtraTTM"),
        "52_week_high": metrics.get("metric", {}).get("52WeekHigh"),
        "52_week_low": metrics.get("metric", {}).get("52WeekLow")
    }

# ----------- FIXED TOOL -----------

def stock_summary(symbol: str) -> str:
    data = {
        "symbol": symbol,
        "price": get_stock_price(symbol),
        "recommendations": get_recommendations(symbol),
        "fundamentals": get_fundamentals(symbol)
    }

    # 🔥 IMPORTANT: Convert to string
    return json.dumps(data, indent=2)

# ----------- Agent -----------

agent = Agent(
    model=OpenAIChat(id="gpt-4.1"),
    tools=[stock_summary],
    show_tool_calls=True,
    markdown=True,
    instructions=[
        "Use tables to display comparisons.",
        "Parse JSON tool outputs carefully before answering."
    ],
    debug_mode=True,
)

# ----------- Run -----------

agent.print_response(
    "Summarize and compare analyst recommendations and fundamentals for TSLA and NVDA"
)