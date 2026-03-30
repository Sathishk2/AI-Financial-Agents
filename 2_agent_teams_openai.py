from phi.agent import Agent
from phi.model.openai import OpenAIChat
from phi.tools.duckduckgo import DuckDuckGo
from phi.tools import tool

import finnhub
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import json

# ---------------------------
# 🔐 Load API Keys
# ---------------------------
load_dotenv()

FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
finnhub_client = finnhub.Client(api_key=FINNHUB_API_KEY)


# ---------------------------
# 🛠 Helper: FORCE STRING OUTPUT
# ---------------------------
def to_json_string(data):
    """Ensure all tool outputs are valid JSON strings"""
    return json.dumps(data, default=str)


# ---------------------------
# 📊 Finnhub Tools (FIXED)
# ---------------------------

@tool
def get_stock_price(symbol: str) -> str:
    """Get current stock price for a symbol"""
    data = finnhub_client.quote(symbol)

    cleaned = {
        "current_price": data.get("c"),
        "high": data.get("h"),
        "low": data.get("l"),
        "open": data.get("o"),
        "previous_close": data.get("pc")
    }

    return to_json_string(cleaned)


@tool
def get_analyst_recommendations(symbol: str) -> str:
    """Get analyst recommendation trends"""
    data = finnhub_client.recommendation_trends(symbol)

    # keep only latest entry
    latest = data[0] if data else {}

    cleaned = {
        "buy": latest.get("buy"),
        "hold": latest.get("hold"),
        "sell": latest.get("sell"),
        "strong_buy": latest.get("strongBuy"),
        "strong_sell": latest.get("strongSell"),
        "period": latest.get("period")
    }

    return to_json_string(cleaned)


@tool
def get_company_info(symbol: str) -> str:
    """Get company profile information"""
    data = finnhub_client.company_profile2(symbol=symbol)

    cleaned = {
        "name": data.get("name"),
        "industry": data.get("finnhubIndustry"),
        "market_cap": data.get("marketCapitalization"),
        "country": data.get("country"),
        "ticker": data.get("ticker")
    }

    return to_json_string(cleaned)


@tool
def get_company_news(symbol: str) -> str:
    """Get latest company news (last 7 days)"""
    today = datetime.utcnow().date()
    past = today - timedelta(days=7)

    data = finnhub_client.company_news(
        symbol,
        _from=past.isoformat(),
        to=today.isoformat()
    )

    cleaned = [
        {
            "headline": item.get("headline"),
            "source": item.get("source"),
            "url": item.get("url"),
            "datetime": item.get("datetime")
        }
        for item in data[:5]  # limit results
    ]

    return to_json_string(cleaned)


# ---------------------------
# 🌐 Web Agent
# ---------------------------

web_agent = Agent(
    name="Web Agent",
    model=OpenAIChat(id="gpt-4o-mini"),
    tools=[DuckDuckGo()],
    instructions=[
        "Always include sources",
        "Be concise and factual"
    ],
    show_tool_calls=True,
    markdown=True,
)


# ---------------------------
# 💰 Finance Agent
# ---------------------------

finance_agent = Agent(
    name="Finance Agent",
    role="Get financial data",
    model=OpenAIChat(id="gpt-4o-mini"),
    tools=[
        get_stock_price,
        get_analyst_recommendations,
        get_company_info,
        get_company_news
    ],
    instructions=[
        "Use tables to display structured data",
        "Summarize analyst recommendations clearly",
        "Keep responses concise"
    ],
    show_tool_calls=True,
    markdown=True,
)


# ---------------------------
# 🤖 Agent Team
# ---------------------------

agent_team = Agent(
    name="Agent Team",
    model=OpenAIChat(id="gpt-4o-mini"),
    team=[web_agent, finance_agent],
    instructions=[
        "Always include sources",
        "Use tables to display data",
        "Combine financial data and news into a single response",
        "Be clear and structured"
    ],
    show_tool_calls=True,
    markdown=True,
)


# ---------------------------
# 🚀 Run Query
# ---------------------------

if __name__ == "__main__":
    agent_team.print_response(
        "Summarize analyst recommendations and share the latest news for NVDA",
        stream=False   # IMPORTANT: keep False
    )