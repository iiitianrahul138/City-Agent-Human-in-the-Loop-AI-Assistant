import os
import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="City Agent",
    page_icon="🌆",
    layout="wide",
)

# ---------- Session State ----------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_actions" not in st.session_state:
    st.session_state.pending_actions = None
if "tool_history" not in st.session_state:
    st.session_state.tool_history = []


# ---------- Lazy-Loaded & Cached Backend ----------
@st.cache_resource
def load_backend():
    import requests
    from langchain.agents import create_agent
    from langchain.agents.middleware import HumanInTheLoopMiddleware
    from langchain_core.runnables import RunnableLambda
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from tavily import TavilyClient

    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

    @tool
    def get_weather(city: str) -> str:
        """Get Current Weather of a city."""
        api_key = os.getenv("OPENWEATHER_API_KEY")
        if not api_key:
            return "Error: OPENWEATHER_API_KEY is missing."

        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": city, "appid": api_key, "units": "metric"},
                timeout=10,
            )
            data = response.json()
        except requests.RequestException as e:
            return f"Error: {e}"

        if str(data.get("cod")) != "200":
            return f"Error: {data.get('message', 'could not fetch weather')}"

        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]
        return f"Weather in {city}: {desc}, {temp}°C"

    @tool
    def get_news(city: str) -> str:
        """Get the latest news about a city."""
        try:
            response = tavily_client.search(
                query=f"latest news in {city}",
                search_depth="basic",
                max_results=3,
            )
        except Exception as e:
            return f"Error fetching news for {city}: {e}"

        results = response.get("results", [])
        if not results:
            return f"No news found for {city}"

        news_list = []
        for r in results:
            title = r.get("title", "No title")
            url = r.get("url", "")
            snippet = r.get("content", "")
            news_list.append(f"- **{title}**\n  🔗 {url}\n  📝 {snippet[:120]}...")

        return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

    return {
        "llm": llm,
        "tools": [get_weather, get_news],
        "create_agent": create_agent,
        "HumanInTheLoopMiddleware": HumanInTheLoopMiddleware,
        "RunnableLambda": RunnableLambda,
        "InMemorySaver": InMemorySaver,
        "Command": Command,
    }


def get_city_chain(require_weather_approval: bool, require_news_approval: bool):
    backend = load_backend()

    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = backend["InMemorySaver"]()

    chain_key = (require_weather_approval, require_news_approval)
    if st.session_state.get("chain_key") == chain_key and "city_chain" in st.session_state:
        return st.session_state.city_chain, backend["Command"]

    interrupt_on = {
        "get_weather": {"allowed_decisions": ["approve", "reject"]} if require_weather_approval else False,
        "get_news": {"allowed_decisions": ["approve", "reject"]} if require_news_approval else False,
    }

    agent = backend["create_agent"](
        backend["llm"],
        tools=backend["tools"],
        system_prompt="You are a helpful city assistant.",
        middleware=[backend["HumanInTheLoopMiddleware"](interrupt_on=interrupt_on)],
        checkpointer=st.session_state.checkpointer,
    )

    Command = backend["Command"]
    RunnableLambda = backend["RunnableLambda"]

    formatted_input = RunnableLambda(
        lambda x: x
        if isinstance(x, Command)
        else {"messages": [{"role": "user", "content": x}]}
    )

    def _extract(result: dict) -> dict:
        if result.get("__interrupt__"):
            return {"interrupt": result["__interrupt__"][0].value["action_requests"]}
        last_msg = result["messages"][-1]
        reply = getattr(last_msg, "text", None) or str(last_msg.content)
        return {"reply": reply}

    formatted_output = RunnableLambda(_extract)

    st.session_state.city_chain = formatted_input | agent | formatted_output
    st.session_state.chain_key = chain_key
    return st.session_state.city_chain, Command


def handle_chain_output(output: dict):
    if "interrupt" in output:
        st.session_state.pending_actions = output["interrupt"]
    else:
        st.session_state.pending_actions = None
        st.session_state.messages.append({"role": "assistant", "content": output["reply"]})


# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚙️ Permission Controls")
    paused = bool(st.session_state.pending_actions)

    require_weather = st.toggle("Approve `get_weather`", value=True, disabled=paused)
    require_news = st.toggle("Approve `get_news`", value=True, disabled=paused)

    st.divider()
    st.subheader("🛡️ Tool Audit Log")
    if not st.session_state.tool_history:
        st.caption("No tool calls reviewed yet.")
    else:
        for item in reversed(st.session_state.tool_history[-10:]):
            badge = "✅" if item["status"] == "Approved" else "❌"
            st.markdown(f"{badge} `{item['name']}({item['args']})`")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.pending_actions = None
        st.session_state.tool_history = []
        st.rerun()


config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ---------- Main UI (Renders Immediately) ----------
st.title("🌆 City Agent")
st.caption("Gemini 3.5 Flash-Lite · OpenWeather + Tavily · RunnableLambda + Human-in-the-Loop")
st.divider()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- Approval Card ----------
if st.session_state.pending_actions:
    actions = st.session_state.pending_actions

    with st.container(border=True):
        st.subheader("🛑 Tool Permission Required")

        if len(actions) == 1:
            action = actions[0]
            st.code(f"{action['name']}({action['args']})", language="python")
            col1, col2 = st.columns(2)
            approve = col1.button("✅ Approve", type="primary", use_container_width=True)
            reject = col2.button("❌ Reject", use_container_width=True)

            if approve or reject:
                decision = (
                    {"type": "approve"}
                    if approve
                    else {
                        "type": "reject",
                        "message": f"Permission denied by user. Do not call '{action['name']}' again; answer without it.",
                    }
                )
                st.session_state.tool_history.append(
                    {
                        "name": action["name"],
                        "args": action["args"],
                        "status": "Approved" if approve else "Rejected",
                    }
                )
                with st.spinner("Resuming agent..."):
                    try:
                        city_chain, Command = get_city_chain(require_weather, require_news)
                        output = city_chain.invoke(
                            Command(resume={"decisions": [decision]}),
                            config=config,
                        )
                        handle_chain_output(output)
                    except Exception as e:
                        st.error(f"Error: {e}")
                st.rerun()
        else:
            selected = []
            for i, action in enumerate(actions):
                st.markdown(f"**{i + 1}. `{action['name']}`** — `{action['args']}`")
                choice = st.radio(
                    f"Decision {i}",
                    options=["Approve", "Reject"],
                    horizontal=True,
                    key=f"tool_decision_{i}",
                    label_visibility="collapsed",
                )
                selected.append(choice)

            if st.button("▶ Submit Decisions", type="primary", use_container_width=True):
                decisions = []
                for action, choice in zip(actions, selected):
                    if choice == "Approve":
                        decisions.append({"type": "approve"})
                        status = "Approved"
                    else:
                        decisions.append(
                            {
                                "type": "reject",
                                "message": f"Permission denied by user. Do not call '{action['name']}' again; answer without it.",
                            }
                        )
                        status = "Rejected"
                    st.session_state.tool_history.append(
                        {"name": action["name"], "args": action["args"], "status": status}
                    )

                with st.spinner("Resuming agent..."):
                    try:
                        city_chain, Command = get_city_chain(require_weather, require_news)
                        output = city_chain.invoke(
                            Command(resume={"decisions": decisions}),
                            config=config,
                        )
                        handle_chain_output(output)
                    except Exception as e:
                        st.error(f"Error: {e}")
                st.rerun()

# ---------- Chat Input ----------
user_input = st.chat_input(
    "Ask about weather or latest news in any city...",
    disabled=bool(st.session_state.pending_actions),
)

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.spinner("Thinking..."):
        try:
            city_chain, _ = get_city_chain(require_weather, require_news)
            output = city_chain.invoke(user_input, config=config)
            handle_chain_output(output)
        except Exception as e:
            st.error(f"Error: {e}")
    st.rerun()