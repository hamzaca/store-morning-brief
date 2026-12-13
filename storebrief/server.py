"""HTTP API (FastAPI) for the web front end in web/, and the built front end itself.

Two roles. An admin decides what every store reads on a given day: generate the brief
with the agents, edit it, publish it. A manager reads the published brief and the
data of their own store, nothing else.

  POST /api/login, POST /api/logout, GET /api/me
  GET  /api/meta                                   stores the user may see, date range, routings
  GET  /api/briefs?date=D                          admin: the state of every store's brief that day
  GET  /api/briefs/{store}/{date}                  the brief (managers: own store, published only)
  POST /api/briefs/{store}/{date}/generate         admin: run the agents, keep the result as a draft
  PUT  /api/briefs/{store}/{date}                  admin: save the edited text, publish or unpublish
  GET  /api/stores/{store}/data?date=D             the store's numbers for that morning
  GET  /api/bench                                  admin: summary of the most recent benchmark run
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agents.pipeline import facts_digest
from .agents.schemas import ISSUE_TYPES, Brief
from .appdb import APP_DB, SESSION_SECONDS, AppDB
from .config import ROOT, RUNS_DIR, endpoint_label
from .eval.metrics import score_run
from .eval.report import recommend
from .llm.client import ROUTING
from .runtime import RunConfig, build_runtime
from .tools.retail import RetailDB, RetailTools

WEB_DIR = ROOT / "web" / "dist" / "web" / "browser"
COOKIE = "sb_session"


class Credentials(BaseModel):
    username: str
    password: str


class GenerateIn(BaseModel):
    routing: str = "tiered"


class BriefIn(BaseModel):
    brief: Brief
    published: bool


class _SPA(StaticFiles):
    """Client-side routes (/admin, /bench) load the app instead of a 404."""
    async def get_response(self, path: str, scope: Any) -> Response:
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            if e.status_code != 404 or path.startswith("api"):
                raise
            return await super().get_response("index.html", scope)


def create_app(db_path: str | Path, profile: str, *, app_db: str | Path = APP_DB,
               cache_dir: str | Path = RUNS_DIR / "_cli_cache", web_dir: Path = WEB_DIR) -> FastAPI:
    retail = RetailDB(db_path)   # fails now, with the "run gen-data" message, rather than on the first request
    tools = RetailTools(retail)
    adb = AppDB(app_db)
    app = FastAPI(title="Store Morning Brief", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)

    # -- who is asking ------------------------------------------------------------
    def user(sb_session: str | None = Cookie(None)) -> dict[str, Any]:
        u = adb.user_for(sb_session) if sb_session else None
        if u is None:
            raise HTTPException(401, "Sign in to continue.")
        return u

    def admin(u: dict = Depends(user)) -> dict[str, Any]:
        if u["role"] != "admin":
            raise HTTPException(403, "Only admins can do this.")
        return u

    def store_day(store: str, date: str, u: dict) -> dict[str, Any]:
        """The store, once the user is allowed to see it and the day is inside the data."""
        if u["role"] != "admin" and u["store_id"] != store:
            raise HTTPException(403, "You only have access to your own store.")
        info = tools.get_store_info(store)
        if "error" in info:
            raise HTTPException(404, f"Unknown store {store}.")
        if "error" in tools.get_weather(info["city"], date):
            raise HTTPException(400, f"There is no data for {date}.")
        return info

    # -- session ------------------------------------------------------------------
    @app.post("/api/login")
    def login(body: Credentials, response: Response) -> dict[str, Any]:
        token = adb.login(body.username, body.password)
        if token is None:
            raise HTTPException(401, "Wrong user name or password.")
        # shortcut: no Secure flag because the server is localhost-only over http; set secure=True behind TLS
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict")
        return adb.user_for(token)  # type: ignore[return-value]

    @app.post("/api/logout")
    def logout(response: Response, sb_session: str | None = Cookie(None)) -> dict[str, bool]:
        if sb_session:
            adb.logout(sb_session)
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(u: dict = Depends(user)) -> dict[str, Any]:
        return u

    @app.get("/api/meta")
    def meta(u: dict = Depends(user)) -> dict[str, Any]:
        stores = [s for s in retail.stores() if u["role"] == "admin" or s["store_id"] == u["store_id"]]
        # the issues table spans the days the generator made eventful: the range worth briefing
        return {"stores": stores, "dates": retail.q("SELECT MIN(date) min, MAX(date) max FROM issues")[0],
                "routings": sorted(ROUTING), "issue_types": ISSUE_TYPES, "profile": profile,
                "endpoint": endpoint_label() if profile == "openai" else None}

    # -- briefs -------------------------------------------------------------------
    @app.get("/api/briefs")
    def briefs(date: str, u: dict = Depends(admin)) -> list[dict[str, Any]]:
        written = adb.briefs_on(date)
        return [{**s, "brief": written.get(s["store_id"])} for s in retail.stores()]

    @app.get("/api/briefs/{store}/{date}")
    def read_brief(store: str, date: str, u: dict = Depends(user)) -> dict[str, Any]:
        store_day(store, date, u)
        b = adb.get_brief(store, date)
        if u["role"] != "admin":   # managers never see drafts, the trace or the cost
            if b is None or not b["published"]:
                raise HTTPException(404, "No brief has been published for this day yet.")
            b.pop("run")
        elif b is None:
            raise HTTPException(404, "No brief has been written for this day yet.")
        return b

    @app.post("/api/briefs/{store}/{date}/generate")
    def generate(store: str, date: str, body: GenerateIn, u: dict = Depends(admin)) -> dict[str, Any]:
        store_day(store, date, u)
        try:
            rt = build_runtime(profile, RunConfig(routing=body.routing), cache_dir=cache_dir, db_path=db_path)
        except ValueError as e:     # unknown routing
            raise HTTPException(400, str(e))
        try:
            r = rt.pipeline.run(store, date)
            run = {**r.to_dict(), "routing": body.routing}
            run["metrics"] = score_run(run, rt.db.issues(store, date), r.evidence)
        except Exception as e:      # an LLM endpoint failure must reach the screen as a message
            raise HTTPException(502, f"The agents could not write the brief: {type(e).__name__}: {e}")
        finally:
            rt.close()
        if r.brief is None:
            raise HTTPException(502, f"The agents produced no valid brief: {r.error}")
        # a regenerated brief is unreviewed text: it goes back to draft
        adb.save_brief(store, date, run.pop("brief"), published=False, by=u["username"], run=run)
        return adb.get_brief(store, date)  # type: ignore[return-value]

    @app.put("/api/briefs/{store}/{date}")
    def save(store: str, date: str, body: BriefIn, u: dict = Depends(admin)) -> dict[str, Any]:
        store_day(store, date, u)
        brief = body.brief.model_dump()
        for i, a in enumerate(brief["actions"], 1):   # the order on screen is the priority
            a["priority"] = i
        adb.save_brief(store, date, brief, published=body.published, by=u["username"])
        return adb.get_brief(store, date)  # type: ignore[return-value]

    @app.get("/api/stores/{store}/data")
    def store_data(store: str, date: str, u: dict = Depends(user)) -> dict[str, Any]:
        info = store_day(store, date, u)
        return facts_digest(tools, store, date, info["city"])

    @app.get("/api/bench")
    def bench(u: dict = Depends(admin)) -> dict[str, Any]:
        runs = sorted(RUNS_DIR.glob("*/summary.json"), key=lambda p: p.stat().st_mtime)
        if not runs:
            raise HTTPException(404, "No benchmark run yet. Run `storebrief bench` first.")
        s = json.loads(runs[-1].read_text(encoding="utf-8"))
        return {**s, "run": runs[-1].parent.name, "recommended": recommend(s)}

    if (web_dir / "index.html").exists():
        app.mount("/", _SPA(directory=web_dir, html=True))
    return app


def serve(db_path: str | Path, profile: str, port: int) -> None:
    import uvicorn
    app = create_app(db_path, profile)
    print(f"storebrief: http://127.0.0.1:{port}  (profile: {profile})")
    if not (WEB_DIR / "index.html").exists():
        print("  API only: the front end is not built. Run `npm install` and `npm run build` in web/, "
              "or `npm start` there for the dev server.")
    # localhost only: with a live endpoint every generated brief costs money
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
