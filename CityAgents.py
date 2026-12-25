"""
City Agent (Middleware + RunnableLambda CLI Version)
====================================================
A command-line Generative AI agent built with Google Gemini, LangChain
`create_agent`, `@wrap_tool_call` Human-in-the-Loop middleware, and
`RunnableLambda` pipelines using OpenWeather and Tavily Search APIs.

Required Environment Variables (.env):
    - GOOGLE_API_KEY
    - OPENWEATHER_API_KEY
    - TAVILY_API_KEY

Run:
    python middleware_agent.py
"""

# Load environment variables (API keys) from the local .env file
from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from tavily import TavilyClient
from rich import print
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.runnables import RunnableLambda


# =============================================================================
# 1. Tool Definitions
# =============================================================================

# Weather Tool (OpenWeatherMap Current Weather API)
@tool
def get_weather(city: str) -> str:
    """Get Current Weather of a city."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()
    print("DEBUG :", data)  # Optional: comment out to hide raw API JSON output

    # Handle invalid city names or API errors
    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]
    return f"Weather in {city}: {desc}, {temp}°C"


# Initialize Tavily client for real-time web/news search
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# News Tool (Tavily Search API)
@tool
def get_news(city: str) -> str:
    """Get the latest news about a city."""
    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3,
    )
    results = response.get("results", [])
    if not results:
        return f"No news found for {city}"

    news_list = []

    # Format each article with title, source link, and short preview snippet
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"-{title}\n 🔗{url}\n 📝{snippet[:100]}..."
        )

    return f"Latest news  in {city}:\n\n" + "\n\n".join(news_list)


# =============================================================================
# 2. Human-in-the-Loop Middleware
# =============================================================================

@wrap_tool_call
def ask_permission(request, handler):
    """Ask for human permission before every tool call."""
    tool_name = request.tool_call["name"]

    decision = input(f"Agent wants to call '{tool_name}'. Approve? (y/n): ")

    # Execute the tool only when explicitly approved
    if decision.lower() == "y":
        return handler(request)

    # Return a denial ToolMessage so the agent answers gracefully without retrying
    return ToolMessage(
        content=f"Permission denied by user. Do not call '{tool_name}' again; answer without it.",
        tool_call_id=request.tool_call["id"],
    )


# =============================================================================
# 3. Agent & RunnableLambda Pipeline Setup
# =============================================================================

# Initialize Google Gemini chat model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Create the agent with both tools and the permission middleware attached
agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant.",
    middleware=[ask_permission],
)

# Wrap raw user text into the message format expected by create_agent
formatted_input = RunnableLambda(
    lambda text: {"messages": [{"role": "user", "content": text}]}
)

# Extract the final plain-text reply from the agent response
formatted_output = RunnableLambda(
    lambda result: result["messages"][-1].text
)

# Compose the end-to-end LCEL pipeline
city_chain = formatted_input | agent | formatted_output


# =============================================================================
# 4. Interactive CLI Loop
# =============================================================================

print("City Agent | type exit to quit")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    print("Bot: ", city_chain.invoke(user_input))
