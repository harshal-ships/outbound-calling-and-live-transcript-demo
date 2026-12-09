"""Northwind — Minimal outbound voice + live transcript demo with local call history."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

from agentduet import (
    Address,
    AudioOut,
    Call,
    CallClosedError,
    ModelSession,
    TranscriptDelta,
    VoiceAgent,
    VoiceModel,
)
from agentduet_adapters.gemini import GeminiLive

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("northwind")
logging.getLogger("agentduet").setLevel(logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
HISTORY_FILE = BASE_DIR / "call_history.json"
PHONE_RE = re.compile(r"^\+?[1-9]\d{6,14}$")
DEFAULT_PROMPT = "Check in briefly and confirm our meeting tomorrow at 2 PM."

ERROR_MESSAGES = {
    "CALLER_ID_NOT_ALLOWED": "Caller ID not permitted for this destination number.",
    "CALL_UNANSWERED": "No answer.",
    "TIMEOUT": "Call timed out with no answer.",
    "QUOTA_EXCEEDED": "Connector call quota exceeded.",
    "INVALID_REQUEST": "Invalid phone number or call request.",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _friendly_error(code: Optional[str], detail: Optional[str] = None) -> str:
    if code and code in ERROR_MESSAGES:
        return ERROR_MESSAGES[code]
    if code and detail:
        return f"Call failed ({code}): {detail}"
    if code:
        return f"Call failed ({code})."
    return detail or "Call failed."


class CallStore:
    """Persists call history and transcripts to a local JSON file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._calls: list[dict] = []
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            self._calls = []
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                # Any call left in dialing/connected across a restart becomes ended.
                dirty = False
                for rec in data:
                    if rec.get("status") in ("dialing", "connected"):
                        rec["status"] = "ended"
                        dirty = True
                self._calls = data
                if dirty:
                    self._save()
        except Exception:
            logger.warning("Could not read %s; starting fresh.", self._path, exc_info=True)
            self._calls = []

    def _save(self) -> None:
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._calls, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._path)

    def create(self, phone: str, prompt: str, contact_name: Optional[str] = None) -> dict:
        rec = {
            "id": uuid.uuid4().hex[:12],
            "contact_name": contact_name or "",
            "phone": phone,
            "prompt": prompt,
            "status": "dialing",
            "started_at": _now_iso(),
            "connected_at": None,
            "ended_at": None,
            "duration_seconds": 0,
            "error": None,
            "turns": [],
        }
        self._calls.insert(0, rec)
        self._save()
        return rec

    def get(self, call_id: str) -> Optional[dict]:
        for rec in self._calls:
            if rec["id"] == call_id:
                return rec
        return None

    def summaries(self) -> list[dict]:
        return [
            {
                "id": r["id"],
                "contact_name": r.get("contact_name", ""),
                "phone": r["phone"],
                "prompt": r.get("prompt", ""),
                "status": r["status"],
                "started_at": r["started_at"],
                "connected_at": r.get("connected_at"),
                "ended_at": r.get("ended_at"),
                "duration_seconds": r.get("duration_seconds", 0),
                "error": r.get("error"),
                "turn_count": len(r.get("turns", [])),
            }
            for r in self._calls
        ]

    def update(self, call_id: str, **fields) -> Optional[dict]:
        rec = self.get(call_id)
        if not rec:
            return None
        rec.update(fields)
        if rec.get("connected_at") and rec.get("ended_at"):
            try:
                t0 = datetime.fromisoformat(rec["connected_at"])
                t1 = datetime.fromisoformat(rec["ended_at"])
                rec["duration_seconds"] = max(0, int((t1 - t0).total_seconds()))
            except Exception:
                pass
        self._save()
        return rec

    def append_delta(self, call_id: str, role: str, text: str, ts: str) -> bool:
        rec = self.get(call_id)
        if not rec or not text:
            return False
        turns = rec["turns"]
        if turns and turns[-1]["role"] == role:
            prev = turns[-1]["text"]
            if prev and prev[-1] in ".?!" and not text[0].isspace():
                turns[-1]["text"] += " " + text
            else:
                turns[-1]["text"] += text
        else:
            trimmed = text.lstrip()
            if not trimmed:
                return False
            turns.append({"role": role, "text": trimmed, "ts": ts})
        self._save()
        return True

    def delete(self, call_id: str) -> bool:
        for i, rec in enumerate(self._calls):
            if rec["id"] == call_id:
                self._calls.pop(i)
                self._save()
                return True
        return False


class EventBroker:
    """Minimal fan-out pub/sub for SSE clients."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict]] = set()

    def subscribe(self) -> asyncio.Queue[dict]:
        q: asyncio.Queue[dict] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict]) -> None:
        self._subscribers.discard(q)

    def publish(self, event: dict) -> None:
        event.setdefault("ts", _now_iso())
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except asyncio.QueueEmpty:
                    pass


store = CallStore(HISTORY_FILE)
broker = EventBroker()
call_lock = asyncio.Lock()

agent: Optional[VoiceAgent] = None
agent_task: Optional[asyncio.Task] = None
active_call: Optional[Call] = None
active_call_id: Optional[str] = None
active_call_task: Optional[asyncio.Task] = None
active_model_session: Optional["_TrackedSession"] = None
hangup_task: Optional[asyncio.Task] = None
hangup_requested: bool = False
last_agent_audio_at: float = 0.0

current_call: dict[str, Optional[str]] = {
    "id": None,
    "status": "idle",
    "phone": None,
    "connected_at": None,
}

HANG_UP_TOOL = types.FunctionDeclaration(
    name="hang_up",
    description=(
        "End the current phone call when the person says goodbye/bye or asks to hang up or end the call. "
        "Do not call this after your greeting or while the conversation is still ongoing."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "reason": types.Schema(
                type=types.Type.STRING,
                description="Short reason for ending the call (e.g. 'user said goodbye').",
            )
        },
    ),
)


def _set_call_state(
    status: str,
    phone: Optional[str],
    *,
    call_id: Optional[str] = None,
    detail: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    cid = call_id or current_call.get("id")
    current_call["id"] = cid
    current_call["status"] = status
    current_call["phone"] = phone

    now = _now_iso()
    if status == "connected":
        current_call["connected_at"] = now
        if cid:
            store.update(cid, status="connected", connected_at=now)
    elif status == "dialing":
        current_call["connected_at"] = None
    elif status == "ended":
        if cid:
            store.update(cid, status="ended", ended_at=now, error=error)
    elif status == "idle":
        current_call["connected_at"] = None

    broker.publish(
        {
            "type": "status",
            "call_id": cid,
            "status": status,
            "phone": phone,
            "connected_at": current_call["connected_at"],
            "detail": detail,
            "calls": store.summaries(),
        }
    )


async def _hangup_when_drained(call: Call) -> None:
    """Wait until the agent finishes speaking its goodbye and audio playout drains, then hang up."""
    try:
        called_at = time.monotonic()
        deadline = called_at + 10.0

        # Give Gemini a moment to start speaking if it waited for the tool result first.
        while time.monotonic() < called_at + 2.5:
            if last_agent_audio_at >= called_at - 0.5:
                break
            await asyncio.sleep(0.1)

        # Wait until both the local send buffer is empty and agent audio has been silent for 1.5s
        # (covering remote telephony playout latency so the goodbye is never clipped).
        while time.monotonic() < deadline:
            try:
                buf_size = await call.get_send_audio_buffer_size()
            except Exception:
                break
            silent_for = time.monotonic() - last_agent_audio_at
            if buf_size == 0 and silent_for >= 1.5:
                break
            await asyncio.sleep(0.15)

        await call.close()
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("delayed hangup cleanup error", exc_info=True)


async def handle_tool(name: str, args: dict) -> dict:
    global hangup_task, hangup_requested
    if name == "hang_up":
        reason = args.get("reason", "requested by callee")
        rec = store.get(active_call_id) if active_call_id else None
        user_has_spoken = bool(rec and any(t.get("role") == "user" for t in rec.get("turns", [])))
        if not user_has_spoken:
            logger.info("Ignoring premature hang_up before caller spoke (%s)", reason)
            return {
                "status": "rejected",
                "note": "The caller has not asked to hang up. Stay on the line and wait for their reply.",
            }
        logger.info("Agent requested hang_up (%s)", reason)
        if active_call is not None:
            hangup_requested = True
            if hangup_task is None or hangup_task.done():
                hangup_task = asyncio.create_task(_hangup_when_drained(active_call))
            return {
                "status": "ok",
                "note": "Call will disconnect automatically right after you finish speaking goodbye.",
            }
        return {"status": "no_active_call"}
    return {"error": f"unknown tool: {name}"}


class _IdleModel(VoiceModel):
    async def open(self) -> ModelSession:
        raise RuntimeError("Inbound calls are not enabled in this outbound demo.")


class _TrackedSession(ModelSession):
    def __init__(self, inner: ModelSession, call_id: str, phone: str) -> None:
        self._inner = inner
        self._call_id = call_id
        self._phone = phone
        self._closed = False

    async def push_audio(self, pcm: bytes) -> None:
        await self._inner.push_audio(pcm)

    async def events(self):
        global last_agent_audio_at
        async for ev in self._inner.events():
            if isinstance(ev, AudioOut):
                last_agent_audio_at = time.monotonic()
            yield ev

    async def send_tool_result(self, call_id: str, result: dict) -> None:
        await self._inner.send_tool_result(call_id, result)

    async def inject_instruction(self, text: str) -> None:
        """Inject a live mid-call instruction into the active Gemini Live session."""
        raw_session = getattr(self._inner, "_session", None)
        if raw_session is None:
            raise RuntimeError("Active model session does not support live instructions.")
        await raw_session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "[LIVE ADMIN UPDATE — do not read this tag or mention an admin; "
                            f"naturally incorporate this update right away in your next reply to the caller]: {text}"
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

    async def close(self) -> None:
        global active_model_session
        if active_model_session is self:
            active_model_session = None
        if not self._closed:
            self._closed = True
            if current_call.get("id") == self._call_id and current_call.get("status") != "ended":
                _set_call_state("ended", self._phone, call_id=self._call_id, detail="Call ended")
        await self._inner.close()


class _TrackedModel(VoiceModel):
    def __init__(self, inner: VoiceModel, call_id: str, phone: str) -> None:
        self._inner = inner
        self._call_id = call_id
        self._phone = phone

    async def open(self) -> ModelSession:
        global active_model_session
        session = await self._inner.open()
        tracked = _TrackedSession(session, self._call_id, self._phone)
        active_model_session = tracked
        _set_call_state("connected", self._phone, call_id=self._call_id)
        return tracked


async def handle_transcript(delta: TranscriptDelta) -> None:
    if not delta.text:
        return
    cid = active_call_id or current_call.get("id")
    ts = _now_iso()
    if cid:
        if not store.append_delta(cid, delta.role, delta.text, ts):
            return
    broker.publish(
        {
            "type": "transcript",
            "call_id": cid,
            "role": delta.role,
            "text": delta.text,
            "ts": ts,
        }
    )


def _missing_env() -> list[str]:
    required = (
        "AGENTDUET_API_KEY",
        "AGENTDUET_CONNECTOR_UUID",
        "AGENTDUET_SUBSCRIBER_ID",
        "GEMINI_API_KEY",
    )
    return [k for k in required if not os.getenv(k)]


async def _run_agent(va: VoiceAgent) -> None:
    try:
        await va.serve(_IdleModel())
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("VoiceAgent serve() stopped with error")
        broker.publish({"type": "agent_status", "agent_connected": False})
        broker.publish({"type": "error", "detail": f"AgentDuet connection error: {exc}"})


class _ObservableVoiceAgent(VoiceAgent):
    async def place_call(
        self,
        dest: Address,
        model: VoiceModel,
        *,
        subscriber_id: Optional[str] = None,
        subscriber: Optional[str] = None,
        ring_time_seconds: int = 60,
        call_id: Optional[str] = None,
    ) -> None:
        global active_call_task
        if subscriber_id is None and subscriber is not None:
            subscriber_id = subscriber
        if self._sm is None:
            raise RuntimeError("place_call requires serve() to be running (is_serving is False)")
        active_call_task = asyncio.create_task(
            self._place_outbound(
                self._sm,
                dest,
                model,
                subscriber_id=subscriber_id,
                ring_time_seconds=ring_time_seconds,
                call_id=call_id,
            )
        )

    async def _place_outbound(
        self,
        sm,
        dest: Address,
        model: VoiceModel,
        *,
        subscriber_id: str,
        ring_time_seconds: int = 60,
        call_id: Optional[str] = None,
    ) -> None:
        global active_call, active_call_id, active_call_task, hangup_task, hangup_requested
        call = None
        ms = None
        try:
            session = await sm.open_session(uuid.uuid4().hex, subscriber_id)
            call = await session.make_call(dest)
            active_call = call
            if hangup_requested:
                _set_call_state("ended", dest.value, call_id=call_id, detail="Call cancelled")
                return

            logger.info("outbound call=%s -> %s (from %s)", call.id, dest.value, subscriber_id)
            result = await call.dial(ring_time_seconds=ring_time_seconds)
            if not result:
                if hangup_requested:
                    _set_call_state("ended", dest.value, call_id=call_id, detail="Call cancelled")
                    return
                code = getattr(result, "error_code", None)
                detail = getattr(result, "error_content", None) or getattr(result, "message", None)
                msg = _friendly_error(code, detail)
                logger.error("dial failed for %s: %s (%s)", call.id, code, detail)
                broker.publish({"type": "error", "call_id": call_id, "detail": msg})
                _set_call_state("ended", dest.value, call_id=call_id, detail=msg, error=msg)
                return

            if hangup_requested:
                _set_call_state("ended", dest.value, call_id=call_id, detail="Call cancelled")
                return

            ms = await model.open()
            await self._bridge(call, ms)
        except asyncio.CancelledError:
            _set_call_state("ended", dest.value, call_id=call_id, detail="Call cancelled")
            raise
        except CallClosedError:
            detail = "Call cancelled" if hangup_requested else "Call ended"
            _set_call_state("ended", dest.value, call_id=call_id, detail=detail)
        except Exception as exc:
            if hangup_requested:
                _set_call_state("ended", dest.value, call_id=call_id, detail="Call ended")
            else:
                logger.exception("outbound call failed")
                msg = f"Call error: {exc}"
                broker.publish({"type": "error", "call_id": call_id, "detail": msg})
                _set_call_state("ended", dest.value, call_id=call_id, detail=msg, error=msg)
        finally:
            if hangup_task is not None and not hangup_task.done():
                hangup_task.cancel()
            hangup_task = None
            hangup_requested = False
            if active_call is call:
                active_call = None
            if active_call_id == call_id:
                active_call_id = None
            if active_call_task is asyncio.current_task():
                active_call_task = None
            if ms is not None:
                try:
                    await ms.close()
                except Exception:
                    pass
            if call is not None:
                try:
                    await call.close()
                except Exception:
                    pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global agent, agent_task
    if os.getenv("AGENTDUET_API_KEY") and os.getenv("AGENTDUET_CONNECTOR_UUID"):
        agent = _ObservableVoiceAgent.from_env(
            tools=handle_tool,
            on_transcript=handle_transcript,
            inbound=None,
        )
        agent_task = asyncio.create_task(_run_agent(agent))
        for _ in range(30):
            if agent.is_serving:
                break
            await asyncio.sleep(0.1)
    else:
        logger.warning("Missing env vars: %s", ", ".join(_missing_env()))

    try:
        yield
    finally:
        if active_call is not None:
            try:
                await active_call.close()
            except Exception:
                pass
        if active_call_task and not active_call_task.done():
            active_call_task.cancel()
        if agent_task:
            agent_task.cancel()
            try:
                await agent_task
            except asyncio.CancelledError:
                pass


app = FastAPI(title="Northwind", lifespan=lifespan)


class CallRequest(BaseModel):
    phone: str
    contact_name: Optional[str] = None
    prompt: Optional[str] = None


class InstructionRequest(BaseModel):
    text: str


def _normalize_phone(raw: str) -> str:
    cleaned = re.sub(r"[^\d+]", "", raw)
    if cleaned.count("+") > 1 or ("+" in cleaned and not cleaned.startswith("+")):
        raise ValueError("Enter a valid phone number with country code (e.g. +6591234567).")
    if not PHONE_RE.match(cleaned):
        raise ValueError("Enter a valid phone number with country code (e.g. +6591234567).")
    return cleaned if cleaned.startswith("+") else f"+{cleaned}"


def _build_instruction(prompt: str, contact_name: Optional[str] = None) -> str:
    who = f"You are calling {contact_name}. " if contact_name else ""
    return (
        "You are an outbound voice assistant calling from Northwind. "
        f"{who}"
        "Speak concisely, naturally, and politely in English. Keep each turn to 1-2 short sentences. "
        "Stay on the line while the conversation is active and do not hang up after your greeting. "
        "When the person says goodbye/bye or asks you to hang up or end the call, "
        "say a brief goodbye and call the hang_up tool. "
        f"Goal for this call: {prompt}"
    )


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        BASE_DIR / "index.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/status")
async def status() -> dict:
    return {
        "agent_connected": bool(agent and agent.is_serving),
        "missing_env": _missing_env(),
        "call": current_call,
    }


@app.get("/api/calls")
async def list_calls() -> dict:
    return {"calls": store.summaries()}


@app.get("/api/calls/{call_id}")
async def get_call(call_id: str) -> dict:
    rec = store.get(call_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Call not found")
    return rec


@app.delete("/api/calls/{call_id}")
async def delete_call(call_id: str) -> dict:
    if call_id == active_call_id and current_call.get("status") in ("dialing", "connected"):
        raise HTTPException(status_code=409, detail="Cannot delete an active call.")
    if not store.delete(call_id):
        raise HTTPException(status_code=404, detail="Call not found")
    broker.publish({"type": "history_updated", "calls": store.summaries()})
    return {"ok": True}


@app.post("/api/call")
async def make_call(req: CallRequest) -> dict:
    global active_call_id, hangup_requested
    missing = _missing_env()
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Missing required environment variables: {', '.join(missing)}",
        )
    if agent is None or not agent.is_serving:
        raise HTTPException(
            status_code=503,
            detail="AgentDuet is not connected yet. Check your credentials in .env.",
        )

    try:
        phone = _normalize_phone(req.phone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    prompt = (req.prompt or "").strip() or DEFAULT_PROMPT
    contact_name = (req.contact_name or "").strip() or None

    async with call_lock:
        if current_call.get("status") in ("dialing", "connected"):
            raise HTTPException(
                status_code=409,
                detail=f"A call to {current_call.get('phone')} is already active.",
            )

        hangup_requested = False
        rec = store.create(phone, prompt, contact_name=contact_name)
        active_call_id = rec["id"]

        greeting = (
            f"The person ({contact_name}) just picked up your outbound phone call. Greet them briefly by name and state why you are calling."
            if contact_name
            else "The person just picked up your outbound phone call. Greet them briefly and state why you are calling."
        )

        gemini = GeminiLive(
            instruction=_build_instruction(prompt, contact_name=contact_name),
            greeting=greeting,
            tools=[HANG_UP_TOOL],
            api_key=os.getenv("GEMINI_API_KEY"),
        )
        # google-genai 3.x defaults to v1; Gemini Live (bidiGenerateContent) requires v1beta.
        gemini._client = genai.Client(
            vertexai=False,
            api_key=os.getenv("GEMINI_API_KEY"),
            http_options={"api_version": "v1beta"},
        )
        model = _TrackedModel(gemini, call_id=rec["id"], phone=phone)
        subscriber_id = os.getenv("AGENTDUET_SUBSCRIBER_ID")

        _set_call_state("dialing", phone, call_id=rec["id"])
        try:
            await agent.place_call(
                Address.telco(phone),
                model,
                subscriber_id=subscriber_id,
                call_id=rec["id"],
            )
        except Exception as exc:
            logger.exception("place_call failed")
            active_call_id = None
            msg = f"Dial failed: {exc}"
            _set_call_state("ended", phone, call_id=rec["id"], detail=msg, error=msg)
            broker.publish({"type": "error", "call_id": rec["id"], "detail": msg})
            raise HTTPException(status_code=500, detail=msg)

    return {"ok": True, "call_id": rec["id"], "phone": phone}


@app.post("/api/hangup")
async def hangup_call() -> dict:
    global hangup_requested
    hangup_requested = True
    call = active_call
    task = active_call_task
    phone = current_call.get("phone")
    cid = current_call.get("id")
    was_active = current_call.get("status") in ("dialing", "connected")

    if call is not None:
        try:
            await asyncio.wait_for(call.close(), timeout=3.0)
        except Exception:
            logger.debug("call.close() timed out or errored during hangup", exc_info=True)
    if task is not None and not task.done():
        task.cancel()
    if was_active and current_call.get("status") != "ended":
        _set_call_state("ended", phone, call_id=cid, detail="Call ended")
    if call is not None or task is not None or was_active:
        return {"ok": True}
    return {"ok": False, "detail": "No active call"}


@app.post("/api/instruct")
async def instruct_agent(req: InstructionRequest) -> dict:
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Instruction cannot be empty.")
    if current_call.get("status") != "connected" or active_model_session is None:
        raise HTTPException(status_code=409, detail="No live call is connected.")
    try:
        await active_model_session.inject_instruction(text)
    except Exception as exc:
        logger.exception("inject_instruction failed")
        raise HTTPException(status_code=500, detail=f"Failed to send instruction: {exc}")
    logger.info("Injected live admin instruction: %s", text)
    return {"ok": True, "text": text}


@app.get("/api/events")
async def events() -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        q = broker.subscribe()
        try:
            active_turns = []
            if current_call.get("id"):
                rec = store.get(current_call["id"])
                if rec:
                    active_turns = list(rec.get("turns", []))
            init_payload = {
                "type": "init",
                "agent_connected": bool(agent and agent.is_serving),
                "missing_env": _missing_env(),
                "call": current_call,
                "calls": store.summaries(),
                "turns": active_turns,
                "ts": _now_iso(),
            }
            yield f"data: {json.dumps(init_payload)}\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            broker.unsubscribe(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
