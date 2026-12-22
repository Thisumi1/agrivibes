# Architecture

GitHub draws the diagram below. Boxes marked **new** are this fork's additions.

```mermaid
flowchart LR
    farmer(["Farmer's browser"]) -->|"HTTP 7860"| frontend

    subgraph server["AWS EC2, Mumbai, Ubuntu 24.04, Docker Compose"]
        frontend["frontend :7860, the only public port<br/>Gradio UI"]

        subgraph backend["backend :8000, internal only"]
            chat["FastAPI POST /chat"]
            clarifier["Clarifier (Case 5, new)<br/>reads the redacted message, skips attacks,<br/>asks at most two questions"]
            subgraph orch["Orchestrator agent"]
                mw["Middleware, in order:<br/>PromptInjectionCheck (Case 3, new)<br/>InputModeration<br/>PII redaction: NIC (new) and phone<br/>model and tool call limits"]
                tools["Tools: save_requirements, list_fields"]
                mw --> tools
            end
            weather["Weather agent<br/>ToolOutputFence"]
            farm["Farm context agent<br/>ToolOutputFence"]
            know["Knowledge agent, FieldOracle<br/>DocumentFence (Case 3, new)"]
            advice["Advisory agent<br/>DoseRangeCheck"]
            state[("In-memory state: conversations,<br/>farmer store, pending questions")]

            chat --> clarifier
            clarifier -->|"nothing missing"| mw
            tools -->|"ask_weather_agent"| weather
            tools -->|"ask_farm_context_agent"| farm
            tools -->|"ask_knowledge_agent"| know
            tools -->|"ask_advisory_agent"| advice
            clarifier <--> state
            tools <--> state
        end

        fieldsat["fieldsat :8001, internal only<br/>FieldSat MCP server"]
    end

    frontend -->|"POST /chat"| chat
    clarifier -.->|"needs_clarification: the question goes straight back, no agent runs"| frontend
    weather -->|"MCP"| fieldsat
    farm -->|"MCP"| fieldsat
    fieldsat --> cdse["Copernicus CDSE<br/>Sentinel-2 NDVI"]
    fieldsat --> meteo["Open-Meteo<br/>rain history and forecast"]
    know -->|"search_knowledge"| pine[("Pinecone<br/>document chunks")]
    backend -.->|"model calls"| openai["OpenAI<br/>chat, embeddings, moderation"]
    backend -.->|"traces, NIC and phone masked"| lf["Langfuse<br/>environment production"]
```

## A chat turn

1. The browser sends the message to the frontend, which calls `POST /chat` on the backend over the private Docker network.
2. **Clarifier** (in `ChatService`, before the orchestrator). Attack-like messages skip it. Otherwise a model reads the
   message after NICs and phone numbers are redacted. If a field or problem is missing, the farmer gets one short question
   and no agent runs. After two unanswered questions, a fixed statement says what is missing.
3. **Orchestrator middleware.** The injection check refuses override attempts without calling a model. Moderation runs.
   NICs and phone numbers are redacted on the way in and out. Model and tool call limits apply.
4. The orchestrator calls the specialists it needs. FieldSat output passes through `ToolOutputFence`. Retrieved
   passages pass through `DocumentFence`, which removes instruction-like lines and records them. The Advisory agent's
   answer goes through `DoseRangeCheck`.
5. The answer returns to the frontend, and the trace goes to Langfuse with personal data masked.

## What is exposed

| Service | Port | Reachable from |
| --- | --- | --- |
| Frontend | 7860 | The internet (security group: TCP 7860 from anywhere) |
| Backend | 8000 | Other containers only |
| FieldSat | 8001 | Other containers only |
| SSH | 22 | The maintainer's IPv4 address only (a /32 rule) |

Secrets live in a `.env` file on the server (permissions 600) and are not in the repository.

## State

Conversations, the farmer store and pending Ask First questions are in memory, and the backend runs one worker. A restart
forgets them. Documents are kept in Pinecone.