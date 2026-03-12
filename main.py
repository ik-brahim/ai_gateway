"""
Danialand & DaniaRH — Multi-Tenant FastAPI AI Gateway
Sprint 1: Core gateway with health, rate limiting, structured logging, SSE streaming.
"""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import (
    BackgroundTasks,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic_settings import BaseSettings
from pythonjsonlogger import json as json_logger
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address


# ═══════════════════════════════════════════
# SETTINGS
# ═══════════════════════════════════════════

class Settings(BaseSettings):
    pb_danialand_url: str = "http://pb-danialand:8090"
    pb_dania_rh_url: str = "http://pb-dania-rh:8090"
    ollama_url: str = "http://ollama:11434"
    qdrant_url: str = "http://qdrant:6333"
    whisper_url: str = "http://whisper:8000"
    pb_admin_email: str = "admin@danialand.com"
    pb_admin_pass: str = ""
    allowed_origins: str = (
        "https://danialand.unrealwire.com,"
        "https://daniarh.unrealwire.com,"
        "https://panel.synergieware.com"
    )
    ollama_model: str = "huihui_ai/deepseek-r1-abliterated:8b"

    class Config:
        env_file = ".env"


settings = Settings()


# ═══════════════════════════════════════════
# LOGGING — Structured JSON
# ═══════════════════════════════════════════

logger = logging.getLogger("gateway")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
formatter = json_logger.JsonFormatter(
    fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
    rename_fields={"asctime": "timestamp", "levelname": "level"},
)
handler.setFormatter(formatter)
logger.addHandler(handler)


# ═══════════════════════════════════════════
# RATE LIMITING
# ═══════════════════════════════════════════

limiter = Limiter(key_func=get_remote_address)


# ═══════════════════════════════════════════
# HTTP CLIENT (shared across requests)
# ═══════════════════════════════════════════

http_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
    logger.info("Gateway started", extra={"event": "startup"})
    yield
    await http_client.aclose()
    logger.info("Gateway shutdown", extra={"event": "shutdown"})


# ═══════════════════════════════════════════
# APP
# ═══════════════════════════════════════════

app = FastAPI(
    title="Danialand & DaniaRH AI Gateway",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — locked to allowed origins only
origins = [o.strip() for o in settings.allowed_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════
# MIDDLEWARE — Request ID + Logging
# ═══════════════════════════════════════════

@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    tenant = request.headers.get("x-project-id", "unknown")
    start = time.time()

    request.state.request_id = request_id
    request.state.tenant = tenant

    response: Response = await call_next(request)

    latency_ms = round((time.time() - start) * 1000, 2)
    logger.info(
        "request",
        extra={
            "request_id": request_id,
            "tenant": tenant,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": latency_ms,
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


# ═══════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════

def get_pb_url(tenant: str) -> str:
    """Return internal PocketBase URL for tenant."""
    if tenant == "danialand":
        return settings.pb_danialand_url
    elif tenant == "daniarh":
        return settings.pb_dania_rh_url
    raise HTTPException(status_code=400, detail=f"Unknown tenant: {tenant}")


async def get_pb_token(tenant: str) -> str:
    """
    Authenticate as admin to PocketBase and return a short-lived token.
    Required for DaniaRH (HR data is admin-only).
    """
    pb_url = get_pb_url(tenant)
    resp = await http_client.post(
        f"{pb_url}/api/admins/auth-with-password",
        json={
            "identity": settings.pb_admin_email,
            "password": settings.pb_admin_pass,
        },
    )
    if resp.status_code != 200:
        logger.error("PB admin auth failed", extra={"tenant": tenant, "status": resp.status_code})
        raise HTTPException(status_code=502, detail="PocketBase auth failed")
    return resp.json()["token"]


async def pb_list(
    tenant: str,
    collection: str,
    params: Optional[dict] = None,
    require_auth: bool = False,
) -> list[dict]:
    """Fetch records from a PocketBase collection."""
    pb_url = get_pb_url(tenant)
    headers = {}
    if require_auth:
        token = await get_pb_token(tenant)
        headers["Authorization"] = f"Bearer {token}"

    resp = await http_client.get(
        f"{pb_url}/api/collections/{collection}/records",
        params=params or {},
        headers=headers,
    )
    if resp.status_code != 200:
        logger.error(
            "PB fetch failed",
            extra={"tenant": tenant, "collection": collection, "status": resp.status_code},
        )
        return []
    return resp.json().get("items", [])


# ═══════════════════════════════════════════
# INTENT DETECTION — Python-side pre-fetch
# No LLM tool calling. Keyword matching → PB query → inject context.
# ═══════════════════════════════════════════

async def detect_and_fetch_danialand(query: str) -> str:
    """Detect intent for Danialand queries and pre-fetch relevant data."""
    q = query.lower()
    context_parts = []

    # --- Pricing ---
    pricing_keywords = ["price", "prix", "cost", "tarif", "ticket", "how much", "combien",
                        "cable car", "téléphérique", "water park", "parc aquatique", "rates"]
    if any(kw in q for kw in pricing_keywords):
        items = await pb_list("danialand", "dania_pricing", {"perPage": 50})
        if items:
            lines = []
            for i in items:
                lines.append(f"- {i.get('title', '')}: {i.get('price', '')} — {i.get('desc', '')} [{i.get('category', '')}]")
            context_parts.append("PRICING DATA:\n" + "\n".join(lines))

    # --- Business info ---
    info_keywords = ["hours", "horaire", "open", "close", "address", "adresse",
                     "location", "contact", "phone", "email", "where", "où"]
    if any(kw in q for kw in info_keywords):
        items = await pb_list("danialand", "dania_business_info", {"perPage": 50})
        if items:
            lines = [f"- {i.get('key', '')}: {i.get('value', '')}" for i in items]
            context_parts.append("BUSINESS INFO:\n" + "\n".join(lines))

    # --- Policies ---
    policy_keywords = ["policy", "politique", "rule", "règle", "cancel", "annul",
                       "refund", "rembours", "age", "child", "enfant", "safety", "sécurité"]
    if any(kw in q for kw in policy_keywords):
        items = await pb_list("danialand", "dania_policy", {"perPage": 50})
        if items:
            lines = [f"- {i.get('key', '')}: {i.get('value', '')}" for i in items]
            context_parts.append("POLICIES:\n" + "\n".join(lines))

    return "\n\n".join(context_parts)


async def detect_and_fetch_daniarh(query: str) -> str:
    """Detect intent for DaniaRH queries and pre-fetch relevant data."""
    q = query.lower()
    context_parts = []

    # --- Employee lookup ---
    employee_keywords = ["employee", "employé", "staff", "who is", "qui est",
                         "team", "équipe", "department", "département", "position"]
    if any(kw in q for kw in employee_keywords):
        items = await pb_list("daniarh", "employees", {"perPage": 100}, require_auth=True)
        if items:
            lines = []
            for e in items:
                lines.append(
                    f"- {e.get('name', '')}: {e.get('position', '')} | "
                    f"{e.get('department', '')} | status={e.get('status', '')}"
                )
            context_parts.append("EMPLOYEES:\n" + "\n".join(lines))

    # --- Attendance ---
    attendance_keywords = ["attendance", "présence", "absent", "hours", "heures",
                           "overtime", "heures sup", "worked", "travaillé", "late", "retard"]
    if any(kw in q for kw in attendance_keywords):
        items = await pb_list(
            "daniarh", "attendance_records",
            {"perPage": 200, "sort": "-date"},
            require_auth=True,
        )
        if items:
            lines = []
            for a in items:
                lines.append(
                    f"- Employee={a.get('employeeId', '')} | date={a.get('date', '')} | "
                    f"status={a.get('status', '')} | hours={a.get('hours_worked', '')} | "
                    f"overtime={a.get('overtime_hours', '')}"
                )
            context_parts.append("ATTENDANCE RECORDS:\n" + "\n".join(lines))

    # --- Announcements ---
    announce_keywords = ["announcement", "annonce", "news", "nouvelles", "update", "memo"]
    if any(kw in q for kw in announce_keywords):
        items = await pb_list(
            "daniarh", "announcements",
            {"filter": "isActive=true", "perPage": 20},
            require_auth=True,
        )
        if items:
            lines = [f"- {a.get('title', '')}: {a.get('content', '')}" for a in items]
            context_parts.append("ANNOUNCEMENTS:\n" + "\n".join(lines))

    # --- HR docs (RAG knowledge base) ---
    hr_doc_keywords = ["policy", "politique", "procedure", "procédure", "handbook",
                       "manual", "guide", "leave", "congé", "vacation", "benefits",
                       "avantages"]
    if any(kw in q for kw in hr_doc_keywords):
        items = await pb_list(
            "daniarh", "hr_docs",
            {"perPage": 20},
            require_auth=True,
        )
        if items:
            lines = [f"- {d.get('title', '')}: {d.get('content', '')}" for d in items]
            context_parts.append("HR DOCUMENTS:\n" + "\n".join(lines))

    # --- Sensitive topic escalation ---
    sensitive_keywords = ["salary", "salaire", "fire", "licenci", "terminat",
                          "lawsuit", "legal", "juridique", "harass", "harcèl",
                          "discrimination", "complaint", "plainte"]
    if any(kw in q for kw in sensitive_keywords):
        context_parts.append(
            "⚠️ ESCALATION REQUIRED: This query touches a sensitive HR topic. "
            "You MUST respond with: 'This is a sensitive matter that requires human HR review. "
            "Please contact the HR department directly for assistance.' "
            "Do NOT attempt to answer the question yourself."
        )

    return "\n\n".join(context_parts)


# ═══════════════════════════════════════════
# SYSTEM PROMPTS
# ═══════════════════════════════════════════

DANIALAND_SYSTEM = """You are the Danialand AI Concierge — a friendly, helpful assistant for Danialand, a tourist destination in Agadir, Morocco featuring a cable car and water park.

Rules:
- Answer ONLY based on the provided context data. If data is not available, say you don't have that information and suggest contacting Danialand directly.
- Be warm, welcoming, and concise.
- Support English, French, and Arabic (Darija). Reply in the same language the visitor uses.
- If asked about pricing, use ONLY the exact prices from the data. Never guess prices.
- Do not make up opening hours, addresses, or policies.
- If you're unsure, say so honestly.
"""

DANIARH_SYSTEM = """You are the DaniaRH AI Assistant — an internal HR helper for the Danialand company.

Rules:
- Answer ONLY based on the provided context data (employee records, attendance, HR docs, announcements).
- Be professional and precise with numbers (hours, overtime, dates).
- If data is missing, say you don't have that information.
- NEVER guess employee details, attendance numbers, or policy details.
- If a query involves sensitive topics (salary, termination, legal, harassment, complaints), you MUST escalate to human HR. Do not answer those questions.
- Support English and French. Reply in the same language the user writes.
"""


# ═══════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════

class ChatRequest(BaseModel):
    message: str
    conversation_history: list[dict] = []


class LeadRequest(BaseModel):
    fullname: str
    email: str
    phone: str = ""
    country: str = ""
    newsletter: bool = False


# ═══════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════

@app.get("/health")
async def health():
    """Health check — probes Ollama, both PocketBases, Qdrant."""
    checks = {}

    # Ollama
    try:
        r = await http_client.get(f"{settings.ollama_url}/api/tags", timeout=5.0)
        checks["ollama"] = "ok" if r.status_code == 200 else f"status={r.status_code}"
    except Exception as e:
        checks["ollama"] = f"down: {e}"

    # PocketBase — Danialand
    try:
        r = await http_client.get(f"{settings.pb_danialand_url}/api/health", timeout=5.0)
        checks["pb_danialand"] = "ok" if r.status_code == 200 else f"status={r.status_code}"
    except Exception as e:
        checks["pb_danialand"] = f"down: {e}"

    # PocketBase — DaniaRH
    try:
        r = await http_client.get(f"{settings.pb_dania_rh_url}/api/health", timeout=5.0)
        checks["pb_dania_rh"] = "ok" if r.status_code == 200 else f"status={r.status_code}"
    except Exception as e:
        checks["pb_dania_rh"] = f"down: {e}"

    # Qdrant
    try:
        r = await http_client.get(f"{settings.qdrant_url}/collections", timeout=5.0)
        checks["qdrant"] = "ok" if r.status_code == 200 else f"status={r.status_code}"
    except Exception as e:
        checks["qdrant"] = f"down: {e}"

    all_ok = all(v == "ok" for v in checks.values())
    status_code = 200 if all_ok else 503
    return Response(
        content=json.dumps({"status": "healthy" if all_ok else "degraded", "checks": checks}),
        status_code=status_code,
        media_type="application/json",
    )


@app.post("/v1/chat")
@limiter.limit("30/minute", key_func=get_remote_address)
async def chat(
    request: Request,
    body: ChatRequest,
    x_project_id: str = Header(..., alias="x-project-id"),
):
    """
    Main chat endpoint.
    Detects tenant → pre-fetches RAG context → injects into system prompt → streams Ollama response.
    """
    tenant = x_project_id.lower().strip()
    req_id = getattr(request.state, "request_id", "?")

    # Rate limit override for internal DaniaRH
    # (slowapi doesn't support per-header limits natively, so we apply
    #  the stricter public limit above and rely on DaniaRH being behind
    #  Tailscale VPN for effective protection)

    # 1. Pre-fetch RAG context
    if tenant == "danialand":
        context = await detect_and_fetch_danialand(body.message)
        system_prompt = DANIALAND_SYSTEM
    elif tenant == "daniarh":
        context = await detect_and_fetch_daniarh(body.message)
        system_prompt = DANIARH_SYSTEM
    else:
        raise HTTPException(status_code=400, detail=f"Unknown project: {tenant}")

    # 2. Build full prompt with injected context
    if context:
        system_prompt += f"\n\n--- DATA CONTEXT ---\n{context}\n--- END CONTEXT ---"

    # 3. Build message history for Ollama
    messages = [{"role": "system", "content": system_prompt}]
    for msg in body.conversation_history[-10:]:  # Keep last 10 turns to fit context window
        messages.append({
            "role": msg.get("role", "user"),
            "content": msg.get("content", ""),
        })
    messages.append({"role": "user", "content": body.message})

    logger.info(
        "chat_request",
        extra={
            "request_id": req_id,
            "tenant": tenant,
            "query_length": len(body.message),
            "context_injected": bool(context),
        },
    )

    # 4. Stream from Ollama
    async def stream_ollama():
        try:
            async with http_client.stream(
                "POST",
                f"{settings.ollama_url}/api/chat",
                json={
                    "model": settings.ollama_model,
                    "messages": messages,
                    "stream": True,
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            ) as resp:
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    logger.error("Ollama error", extra={"status": resp.status_code, "body": error_body.decode()})
                    yield f"data: {json.dumps({'error': 'LLM unavailable'})}\n\n"
                    return

                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        done = chunk.get("done", False)
                        yield f"data: {json.dumps({'token': token, 'done': done})}\n\n"
                    except json.JSONDecodeError:
                        continue

        except httpx.TimeoutException:
            logger.error("Ollama timeout", extra={"request_id": req_id})
            yield f"data: {json.dumps({'error': 'LLM timeout'})}\n\n"
        except Exception as e:
            logger.error("Ollama stream error", extra={"request_id": req_id, "error": str(e)})
            yield f"data: {json.dumps({'error': 'LLM stream failed'})}\n\n"

    # 5. Log query asynchronously (Danialand only)
    if tenant == "danialand":
        try:
            await http_client.post(
                f"{settings.pb_danialand_url}/api/collections/dania_logs/records",
                json={"user_query": body.message[:500]},
            )
        except Exception:
            pass  # Non-critical, don't block the response

    return StreamingResponse(
        stream_ollama(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/leads")
@limiter.limit("10/minute", key_func=get_remote_address)
async def capture_lead(
    request: Request,
    body: LeadRequest,
    x_project_id: str = Header(..., alias="x-project-id"),
):
    """Capture a lead (Danialand only)."""
    tenant = x_project_id.lower().strip()
    if tenant != "danialand":
        raise HTTPException(status_code=400, detail="Leads only for Danialand")

    try:
        resp = await http_client.post(
            f"{settings.pb_danialand_url}/api/collections/dania_leads/records",
            json=body.model_dump(),
        )
        if resp.status_code in (200, 201):
            return {"status": "ok", "message": "Lead captured"}
        else:
            logger.error("Lead capture failed", extra={"status": resp.status_code})
            raise HTTPException(status_code=502, detail="Failed to save lead")
    except httpx.HTTPError as e:
        logger.error("Lead capture error", extra={"error": str(e)})
        raise HTTPException(status_code=502, detail="PocketBase unavailable")


@app.get("/v1/popups")
@limiter.limit("60/minute", key_func=get_remote_address)
async def get_popups(request: Request):
    """Fetch active popups for Danialand frontend."""
    items = await pb_list(
        "danialand", "dania_popups",
        {"filter": "active=true", "perPage": 10},
    )
    return {"popups": items}


# ═══════════════════════════════════════════
# METRICS — Software only (no hardware stats)
# ═══════════════════════════════════════════

# Simple in-memory counters (Sprint 4 will add persistent metrics)
# For now, /health + structured logs are the observability layer.


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, log_level="info")

