# City Agent — Human-in-the-Loop AI Assistant

An interactive Generative AI agent built with **Gemini**, **LangChain (`HumanInTheLoopMiddleware`)**, **OpenWeather**, **Tavily**, and **Streamlit**. Instead of calling external APIs blindly, the agent pauses mid-execution and waits for explicit human approval before running each tool.

## Features
- **Dynamic Tool Routing:** Automatically decides whether a prompt needs live weather (`get_weather`), recent city news (`get_news`), or both.
- **Human-in-the-Loop Guardrails:** Uses LangChain's `HumanInTheLoopMiddleware` with `InMemorySaver` checkpoints to pause execution and display **Approve / Reject** buttons for single or parallel tool calls.
- **Composable Pipeline:** Wraps the agent with LangChain `RunnableLambda` for clean input/output handling.
- **Live Controls & Audit Log:** Toggle per-tool approval gates in the sidebar and track every approved or rejected call in real time.

## Tech Stack
- **LLM:** Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai`
- **Orchestration:** LangChain, LangGraph (`InMemorySaver`, `Command`)
- **APIs:** OpenWeather Current Weather API, Tavily Search API
- **UI:** Streamlit

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/iiitianrahul138/city-agent.git](https://github.com/iiitianrahul138/city-agent.git)
   cd city-agent
