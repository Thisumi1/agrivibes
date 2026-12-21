# Architecture

GitHub renders the diagram below. Boxes marked **new** are this fork's additions.

```mermaid
flowchart LR
    farmer["Farmer's browser"] -->|"HTTP 7860, the only public port"| frontend

    subgraph server["AWS EC2, Ubuntu 24.04, Docker Compose"]
        frontend["Frontend: Gradio, lesson2 mode"]
        subgraph backend["Backend: FastAPI"]
            direction TB
            input["Input guards: PromptInjectionCheck (new), NIC and phone redaction (new), moderation"]
            clarifier["Clarifier (new): asks for a missing field or problem, at most twice"]
            orch["Orchestrator: LangChain and LangGraph"]
            weather["Weather agent"]
            farm["Farm context agent"]
            know["Knowledge agent: FieldOracle"]
            advice["Advisory agent"]
            fence["DocumentFence (new): removes instruction-like lines from passages"]
            output["Output guards: redaction, dose range check"]
            input --> clarifier --> orch
            orch --> weather & farm & know & advice
            know --> fence
            orch --> output
        end
        fieldsat["FieldSat: MCP server"]
        frontend -->|"HTTP 8000, private"| input
        farm -->|"MCP, 8001, private"| fieldsat
        weather -->|"MCP"| fieldsat
    end

    fieldsat --> cdse["Copernicus CDSE: Sentinel Hub NDVI"]
    fieldsat --> meteo["Open-Meteo: weather"]
    know --> pine[("Pinecone index fieldoracle")]
    orch --> openai["OpenAI: chat and embeddings"]
    backend -.->|"traces, PII masked"| lf["Langfuse, environment production"]
```

## A chat turn

1. The browser sends the message to the frontend, which calls the backend on the private Docker network.
2. **Input guards.** The injection check refuses override attempts without calling any model. NICs and phone numbers
   are redacted. Moderation runs.
3. **Clarifier.** A small model call reads the message. If a field or problem is missing, the farmer gets one short
   question and no agent runs. The pending question is kept in the shared store.
4. **Orchestrator.** Calls the specialist agents it needs. Retrieved passages go through the **DocumentFence** before the
   model sees them, and FieldSat output goes through the baseline `ToolOutputFence`.
5. **Output guards** redact personal data and withhold unsafe doses. Guardrail events become Langfuse scores.

## What is exposed

| Service | Port | Reachable from |
| --- | --- | --- |
| Frontend | 7860 | The internet (security group: TCP 7860 from anywhere) |
| Backend | 8000 | Other containers only |
| FieldSat | 8001 | Other containers only |
| SSH | 22 | The maintainer's IPv4 address only (a /32 rule) |

Secrets live in a `.env` file on the server (permissions 600) and are not in the repository.

## State

The conversation checkpointer and the shared store are in memory, and the backend runs one worker. A restart forgets
conversations, saved fields and pending Ask First questions. Documents are kept in Pinecone.