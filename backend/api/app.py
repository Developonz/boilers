"""Public API and same-origin authentication for the container deployment."""

import os
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials

from shared.auth import KeycloakClient, require_authentication
from shared.auth.security import require_export_authentication
from api.auth_routes import router as auth_router
from api.export_routes import export_router
from api.review_routes import review_router
from shared.storage.database import PostgresStore

store = PostgresStore()


def review_scope(tpp_id, boiler_id):
    for boiler in store.catalog_fleet():
        if boiler["tpp_id"] == tpp_id and boiler["ka_id"] == boiler_id:
            return tpp_id, boiler_id
    raise HTTPException(404, "Boiler not found")

@asynccontextmanager
async def lifespan(app):
    try:
        async with KeycloakClient().session() as keycloak, httpx.AsyncClient(
            base_url=os.environ["ML_SERVICE_URL"],
            timeout=httpx.Timeout(float(os.getenv("ML_REQUEST_TIMEOUT", "300")), connect=5),
            trust_env=False,
        ) as ml:
            app.state.keycloak = keycloak
            app.state.ml = ml
            yield
    finally:
        store.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(auth_router)
app.include_router(review_router(store, None, require_authentication, select_scope=review_scope))
app.include_router(export_router(store, require_export_authentication))

HOP_HEADERS = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"te", b"trailer", b"transfer-encoding", b"upgrade",
}


def forwarded(headers, excluded):
    nominated = {
        item.strip().lower()
        for key, value in headers if key.lower() == b"connection"
        for item in value.split(b",")
    }
    return [(key, value) for key, value in headers
            if key.lower() not in HOP_HEADERS | nominated | excluded]


@app.get("/api/diagnostics", dependencies=[Depends(require_authentication)])
async def diagnostics(tpp_id: str, ka_id: str, at: str):
    url = os.getenv("DATA_SERVICE_URL", "http://data-service:8002").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
            result = await client.get(f"{url}/diagnostics", params=dict(tpp_id=tpp_id, ka_id=ka_id, at=at))
    except httpx.HTTPError as error:
        raise HTTPException(503, "Сервис диагностики недоступен") from error
    return Response(result.content, status_code=result.status_code, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.api_route("/api/{path:path}", methods=["GET", "POST", "HEAD"])
@app.get("/docs")
@app.get("/docs/oauth2-redirect")
@app.get("/redoc")
@app.get("/openapi.json")
async def proxy(request: Request):
    path = request.url.path
    query = request.query_params
    is_public_health = (path == "/api/health" and not (query.get("tpp_id") or query.get("ka_id"))
                        and query.get("deep", "false").lower() in {"false", "0", "off", "no", "f", "n"})
    if path.startswith("/api/") and not is_public_health:
        authorization = request.headers.get("authorization", "").split(maxsplit=1)
        credentials = (HTTPAuthorizationCredentials(scheme=authorization[0], credentials=authorization[1])
                       if len(authorization) == 2 else None)
        await require_authentication(credentials, request.app.state.keycloak)
    raw_path = request.scope["raw_path"]
    if request.scope["query_string"]:
        raw_path += b"?" + request.scope["query_string"]
    target = httpx.URL().copy_with(raw_path=raw_path)
    headers = forwarded(request.headers.raw, {
        b"host", b"content-length", b"accept-encoding", b"authorization", b"cookie", b"x-ml-token",
    })
    headers.append((b"x-ml-token", os.environ["ML_INTERNAL_TOKEN"].encode()))
    try:
        result = await request.app.state.ml.request(
            request.method, target, headers=headers, content=await request.body()
        )
    except httpx.TimeoutException as error:
        raise HTTPException(504, "ML service took too long to respond") from error
    except httpx.RequestError as error:
        raise HTTPException(502, "ML service is unavailable") from error
    response = Response(result.content, status_code=result.status_code)
    response.raw_headers.extend(
        forwarded(result.headers.raw, {b"content-length", b"content-encoding"})
    )
    if request.method == "HEAD" and "content-length" in result.headers:
        response.headers["content-length"] = result.headers["content-length"]
    return response
