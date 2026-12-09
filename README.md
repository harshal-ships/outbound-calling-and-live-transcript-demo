# Northwind — Outbound Calling & Live Transcript Demo

A minimal local demo showing how to place AI-powered outbound phone calls with the **[AgentDuet Python SDK (`1.1.0`)](https://pypi.org/project/agentduet/)** and **Gemini Live**, stream real-time transcripts to the browser over Server-Sent Events (SSE), and guide the AI agent live mid-call.

## Features

- **Outbound AI Voice Calls**: Dial any E.164 phone number via `VoiceAgent.place_call()` bridged to `GeminiLive` (`models/gemini-3.1-flash-live-preview`).
- **Live Transcript (SSE)**: Streams `Agent` and caller turns in real time to a single-file web UI (`index.html`) via `GET /api/events`.
- **Live Admin Guidance (`POST /api/instruct`)**: Inject mid-call instructions (e.g. *"Reschedule the meeting to 4 PM"*) into the active Gemini Live session via `send_client_content` without dropping the call.
- **Graceful AI Hang-Up**: Equipped with a `hang_up` Gemini tool that waits for the agent's goodbye audio to finish playing before disconnecting (`call.close()`).
- **Saved Contacts & Local Call History**: Manage contacts in the left sidebar (`localStorage`) and persist every call's transcript, duration, and status locally in `call_history.json`.

## Architecture

```text
Browser (index.html)
  ├── POST /api/call       ──▶ FastAPI (app.py) ──▶ AgentDuet VoiceAgent.place_call()
  ├── POST /api/instruct   ──▶ Gemini Live WS (send_client_content mid-call)
  ├── POST /api/hangup     ──▶ Call.close()
  ├── GET  /api/calls      ──▶ Local call_history.json
  └── GET  /api/events     ◀── SSE stream (on_transcript + call status)
```

## Prerequisites

- **Python 3.12+** (required by `agentduet>=1.1.0`)
- An **AgentDuet** API key, Connector UUID, and outbound Subscriber ID ([agentduet.com](https://agentduet.com))
- A **Gemini API key** ([aistudio.google.com](https://aistudio.google.com))

## Quickstart

1. **Clone the repo**
   ```bash
   git clone https://github.com/harshal-ships/outbound-calling-and-live-transcript-demo.git
   cd outbound-calling-and-live-transcript-demo
   ```

2. **Create a Python 3.12+ virtual environment and install dependencies**
   ```bash
   uv venv .venv --python 3.12
   uv pip install --python .venv/bin/python --prerelease=allow -r requirements.txt
   ```
   *(Or with `pip`: `python3.12 -m venv .venv && .venv/bin/pip install --pre -r requirements.txt`)*

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Fill in `.env`:
   | Variable | Description |
   | :--- | :--- |
   | `AGENTDUET_API_KEY` | Your AgentDuet API key |
   | `AGENTDUET_CONNECTOR_UUID` | Your AgentDuet connector UUID |
   | `AGENTDUET_SUBSCRIBER_ID` | Your outbound caller ID / line (E.164, e.g. `+6562796909`) |
   | `GEMINI_API_KEY` | Your Google Gemini API key |

4. **Run the server**
   ```bash
   .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000), confirm the sidebar badge shows **Ready**, select or add a contact, and click **Make outbound call**.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves `index.html` (`Cache-Control: no-store`) |
| `GET` | `/api/status` | AgentDuet connection state, missing env vars, active call |
| `GET` | `/api/events` | SSE stream for live transcript deltas and call status |
| `POST` | `/api/call` | Start an outbound call (`{"phone", "contact_name?", "prompt?"}`) |
| `POST` | `/api/instruct` | Inject a live instruction into the active Gemini Live call (`{"text"}`) |
| `POST` | `/api/hangup` | End the active or ringing call |
| `GET` | `/api/calls` | List saved call history summaries |
| `GET` | `/api/calls/{id}` | Fetch a saved call and its full transcript |
| `DELETE` | `/api/calls/{id}` | Delete a past call from `call_history.json` |

## Project Files

- `app.py` — FastAPI backend, `VoiceAgent` lifecycle, Gemini Live adapter (`v1beta`), `hang_up` tool, SSE broker, and local JSON call store.
- `index.html` — Single-file UI with saved contacts, call history sidebar, live agent guidance bar, and real-time transcript view.
- `requirements.txt` — Pinned `agentduet==1.1.0`, `agentduet-adapters[gemini]`, FastAPI, Uvicorn, and `python-dotenv`.
- `.env.example` — Environment variable template.
