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
  GET  /api/admin/usage?date_from=D&date_to=D      admin: LLM calls, tokens and cost per store, model, agent, user, day
  GET  /api/admin/models                           admin: the models in use, the catalogue, the routing tables
  PUT  /api/admin/models                           admin: choose the model of each tier, the routing, the budget
  POST /api/admin/models/check                     admin: one tiny call per tier, to test the models before using them
  GET  /api/admin/logs, /api/admin/logs/stats      admin: the activity log (storebrief/logger.py) and its totals
  DELETE /api/admin/logs?before=D                  admin: delete the events older than a day

Every sign-in, refusal, brief read by a store, generation, edit and settings change is written to the
activity log, and every LLM call a generation makes is kept with its tokens and cost.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .agents.pipeline import facts_digest
from .agents.schemas import ISSUE_TYPES, Brief
from . import __version__
from .appdb import APP_DB, SESSION_SECONDS, AppDB
from .config import ROOT, RUNS_DIR, ModelSpec, Settings, endpoint_label, load_settings
from .eval.metrics import score_run
from .eval.report import recommend
from .llm.client import AGENT_ROLES, CUSTOM, ROUTING, CostTracker, Router
from .logger import STATUSES, ActivityLog, LogAction
from .runtime import RunConfig, apply_tier_models, build_runtime, check_tiers
from .tools.retail import RetailDB, RetailTools

WEB_DIR = ROOT / "web" / "dist" / "web" / "browser"
COOKIE = "sb_session"
TIERS = ("small", "large")          # the tiers the web app runs; 'judge' is only used by `storebrief bench`
MAX_FAILED_SIGN_INS = 5             # per user name ...
FAILED_SIGN_IN_WINDOW_S = 5 * 60    # ... within this window, then sign-in is refused until it has passed


class Credentials(BaseModel):
    username: str
    password: str


class GenerateIn(BaseModel):
    routing: str | None = None      # None: the routing the admin set as default


class TierModel(BaseModel):
    """The model behind one tier: a model of config/models.yaml (`alias`), or another model served by
    the tier's provider (`model`) with its prices in USD per 1M tokens. Neither: the profile's default."""
    alias: str | None = None
    model: str | None = None
    input: float = Field(0, ge=0)
    output: float = Field(0, ge=0)
    cached_input: float | None = Field(None, ge=0)


class ModelSettings(BaseModel):
    """What an admin controls about the agents' models. Stored in app.db, applied to every generation."""
    tiers: dict[str, TierModel] = Field(default_factory=dict)
    routing: str = "tiered"
    role_tiers: dict[str, str] = Field(default_factory=dict)   # routing 'custom': agent -> small | large
    budget_usd: float | None = Field(None, gt=0)               # per brief; the router downgrades as it is used up
    critic: bool = True
    cache: bool = True
    max_investigations: int = Field(2, ge=0, le=5)


class BriefIn(BaseModel):
    brief: Brief
    published: bool
    updated_at: str | None = None   # of the version being edited; None: the editor saw no brief for this day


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
    log = ActivityLog(adb, __version__)
    generating: set[tuple[str, str]] = set()    # store-days whose agents are running in this process
    generating_lock = threading.Lock()
    app = FastAPI(title="Store Morning Brief", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)

    # -- who is asking ------------------------------------------------------------
    def user(sb_session: str | None = Cookie(None)) -> dict[str, Any]:
        u = adb.user_for(sb_session) if sb_session else None
        if u is None:
            raise HTTPException(401, "Sign in to continue.")
        return u

    def admin(request: Request, u: dict = Depends(user)) -> dict[str, Any]:
        if u["role"] != "admin":
            log.add(u["username"], LogAction.AccessDenied, "Failed", store_id=u["store_id"],
                    message=f"{request.method} {request.url.path} is for admins")
            raise HTTPException(403, "Only admins can do this.")
        return u

    def store_day(store: str, date: str, u: dict) -> dict[str, Any]:
        """The store, once the user is allowed to see it and the day is inside the data."""
        if u["role"] != "admin" and u["store_id"] != store:
            log.add(u["username"], LogAction.AccessDenied, "Failed", store_id=u["store_id"],
                    message=f"asked for store {store}")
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
        # A refused attempt is not counted, so the wait ends 5 minutes after the last real failure.
        if log.recent_failures(body.username, FAILED_SIGN_IN_WINDOW_S) >= MAX_FAILED_SIGN_INS:
            raise HTTPException(429, "Too many failed sign-ins for this user name. Wait five minutes, then try again.")
        token = adb.login(body.username, body.password)
        if token is None:
            log.add(body.username, LogAction.LoginFailure, "Failed", message="wrong user name or password")
            raise HTTPException(401, "Wrong user name or password.")
        # shortcut: no Secure flag because the server is localhost-only over http; set secure=True behind TLS
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict")
        u = adb.user_for(token)
        log.add(u["username"], LogAction.Login, store_id=u["store_id"], role=u["role"])  # type: ignore[index]
        return u  # type: ignore[return-value]

    @app.post("/api/logout")
    def logout(response: Response, sb_session: str | None = Cookie(None)) -> dict[str, bool]:
        if sb_session:
            if u := adb.user_for(sb_session):
                log.add(u["username"], LogAction.Logout, store_id=u["store_id"])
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
                "routings": [*sorted(ROUTING), CUSTOM], "default_routing": model_settings().routing,
                "issue_types": ISSUE_TYPES, "profile": profile,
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
            log.add(u["username"], LogAction.ViewBrief, store_id=store, date=date)   # the read receipt
        elif b is None:
            raise HTTPException(404, "No brief has been written for this day yet.")
        return b

    @app.post("/api/briefs/{store}/{date}/generate")
    def generate(store: str, date: str, body: GenerateIn, u: dict = Depends(admin)) -> dict[str, Any]:
        store_day(store, date, u)
        ms = model_settings()
        cfg = RunConfig(routing=body.routing or ms.routing, cache=ms.cache, critic=ms.critic, budget_usd=ms.budget_usd,
                        max_investigations=ms.max_investigations, role_tiers=ms.role_tiers)
        with generating_lock:   # two clicks, or two admins, must not pay for the same brief twice
            if (store, date) in generating:
                raise HTTPException(409, "The agents are already writing this brief. Wait for them to finish.")
            generating.add((store, date))
        try:
            with log.timed(u["username"], LogAction.GenerateBrief, store_id=store, date=date, routing=cfg.routing) as info:
                try:
                    settings = live_settings(ms)
                    rt = build_runtime(profile, cfg, cache_dir=cache_dir, db_path=db_path, settings=settings)
                except (KeyError, ValueError) as e:     # unknown routing, or a model that left models.yaml
                    raise HTTPException(400, str(e.args[0] if e.args else e))
                tracker = CostTracker(budget_usd=cfg.budget_usd)
                try:
                    r = rt.pipeline.run(store, date, tracker)
                    run = {**r.to_dict(), "routing": cfg.routing}
                    run["metrics"] = score_run(run, rt.db.issues(store, date), r.evidence)
                except Exception as e:      # an LLM endpoint failure must reach the screen as a message
                    raise HTTPException(502, f"The agents could not write the brief: {type(e).__name__}: {e}")
                finally:                    # a run that failed still cost money: its calls are kept either way
                    rt.close()
                    info["llm_usage"] = keep_calls(tracker, settings, u, info["id"], store, date)
                if r.brief is None:
                    raise HTTPException(502, f"The agents produced no valid brief: {r.error}")
                info["recall"] = run["metrics"]["recall"]
                # a regenerated brief is unreviewed text: it goes back to draft
                adb.save_brief(store, date, run.pop("brief"), published=False, by=u["username"], run=run)
        finally:
            with generating_lock:
                generating.discard((store, date))
        return adb.get_brief(store, date)  # type: ignore[return-value]

    @app.put("/api/briefs/{store}/{date}")
    def save(store: str, date: str, body: BriefIn, u: dict = Depends(admin)) -> dict[str, Any]:
        store_day(store, date, u)
        brief = body.brief.model_dump()
        for i, a in enumerate(brief["actions"], 1):   # the order on screen is the priority
            a["priority"] = i
        was = adb.get_brief(store, date) or {}
        action = (LogAction.PublishBrief if body.published else
                  LogAction.UnpublishBrief if was.get("published") else LogAction.SaveBrief)
        if not adb.save_brief(store, date, brief, published=body.published, by=u["username"], seen=body.updated_at):
            now = adb.get_brief(store, date) or was    # what the other person saved, or generated, meanwhile
            message = (f"{now.get('updated_by', 'Someone')} changed this brief at {now.get('updated_at', '')[11:16]}, "
                       "after you opened it. Your text was not saved.")
            log.add(u["username"], action, "Failed", store_id=store, date=date, message=message)
            raise HTTPException(409, message)
        log.add(u["username"], action, store_id=store, date=date, headline=brief["headline"], actions=len(brief["actions"]))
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

    # -- admin: models ------------------------------------------------------------
    def model_settings() -> ModelSettings:
        return ModelSettings(**(adb.get_setting("llm") or {}))

    def live_settings(ms: ModelSettings) -> Settings:
        """config/models.yaml with the admin's choice of model per tier applied to the profile."""
        s = load_settings()
        apply_tier_models(s, profile, {t: m.model_dump() for t, m in ms.tiers.items()})
        return s

    def keep_calls(tracker: CostTracker, settings: Settings, u: dict, activity_id: int,
                   store: str | None = None, date: str | None = None) -> dict[str, Any]:
        """Write the tracker's calls to the usage ledger. Returns their summary, for the activity log."""
        rows = tracker.to_rows()
        for r in rows:
            spec = settings.model(r["model"])
            r["provider"], r["model_name"] = spec.provider, spec.model
        adb.add_calls(rows, username=u["username"], activity_id=activity_id, store_id=store, brief_date=date)
        c = tracker.summary()
        return {**{k: round(c[k], 6) for k in ("calls", "cache_hits", "input_tokens", "cached_input_tokens",
                                               "output_tokens", "cost_usd", "saved_usd")},
                "models": sorted({r["model_name"] for r in rows})}

    def describe(m: ModelSpec) -> dict[str, Any]:   # never the provider's settings: they hold the API key
        return {"alias": m.alias, "provider": m.provider, "model": m.model, "input": m.price.input,
                "output": m.price.output, "cached_input": m.price.cached_input}

    def models_view() -> dict[str, Any]:
        ms, base = model_settings(), load_settings()
        try:
            live, problem = live_settings(ms), None
        except KeyError as e:    # a chosen model was removed from models.yaml: show the defaults and say so
            live, problem = base, str(e.args[0])
        return {"profile": profile, "endpoint": endpoint_label() if profile == "openai" else None,
                "settings": ms.model_dump(), "problem": problem,
                "defaults": {t: describe(base.model(getattr(base.profile(profile), t))) for t in TIERS},
                "active": {t: describe(live.model(getattr(live.profile(profile), t))) for t in TIERS},
                "catalogue": [describe(m) for m in base.models.values()],
                "roles": AGENT_ROLES,
                "routings": {**ROUTING, CUSTOM: Router(CUSTOM, base.profile(profile), ms.role_tiers).table}}

    @app.get("/api/admin/models")
    def read_models(u: dict = Depends(admin)) -> dict[str, Any]:
        return models_view()

    @app.put("/api/admin/models")
    def save_models(body: ModelSettings, u: dict = Depends(admin)) -> dict[str, Any]:
        body.tiers = {t: m for t, m in body.tiers.items() if m.alias or (m.model or "").strip()}
        if set(body.tiers) - set(TIERS):
            raise HTTPException(400, f"The tiers are {list(TIERS)}.")
        try:
            Router(body.routing, live_settings(body).profile(profile), body.role_tiers)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e.args[0] if e.args else e))
        before, after = model_settings().model_dump(), body.model_dump()
        adb.set_setting("llm", after)
        log.add(u["username"], LogAction.UpdateModelSettings,
                changed={k: {"from": before[k], "to": after[k]} for k in after if before[k] != after[k]})
        return models_view()

    @app.post("/api/admin/models/check")
    def check_models(u: dict = Depends(admin)) -> dict[str, Any]:
        settings = live_settings(model_settings())
        prof, tracker = settings.profile(profile), CostTracker()
        with log.timed(u["username"], LogAction.CheckModels) as info:
            rows = check_tiers(settings, prof, TIERS, tracker)
            info["llm_usage"] = keep_calls(tracker, settings, u, info["id"])
            info["failed"] = [r["tier"] for r in rows if not r["ok"]]
        return {"rows": rows}

    # -- admin: usage and activity -----------------------------------------------
    @app.get("/api/admin/usage")
    def usage(date_from: dt.date | None = None, date_to: dt.date | None = None, u: dict = Depends(admin)) -> dict[str, Any]:
        return adb.usage(date_from and date_from.isoformat(), date_to and date_to.isoformat())

    @app.get("/api/admin/logs")
    def logs(action: str | None = None, username: str | None = None, status: str | None = None,
             store: str | None = None, date_from: dt.date | None = None, date_to: dt.date | None = None,
             search: str | None = None, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
             u: dict = Depends(admin)) -> dict[str, Any]:
        return log.query(actions=[action] if action else None, username=username, status=status, store_id=store,
                         date_from=date_from and date_from.isoformat(), date_to=date_to and date_to.isoformat(),
                         search=search, limit=limit, offset=offset)

    @app.get("/api/admin/logs/stats")
    def logs_stats(u: dict = Depends(admin)) -> dict[str, Any]:
        return {**log.stats(), "actions": [a.value for a in LogAction], "statuses": STATUSES}

    @app.delete("/api/admin/logs")
    def purge_logs(before: dt.date, u: dict = Depends(admin)) -> dict[str, int]:
        deleted = log.purge(before.isoformat())
        log.add(u["username"], LogAction.PurgeLogs, before=before.isoformat(), deleted=deleted)
        return {"deleted": deleted}

    if (web_dir / "index.html").exists():
        app.mount("/", _SPA(directory=web_dir, html=True))
    return app


def serve(db_path: str | Path, profile: str, port: int) -> None:
    import uvicorn
    # the activity log also goes to the console (logger "storebrief"); uvicorn keeps its own, quieter, level
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s  %(message)s")
    app = create_app(db_path, profile)
    print(f"storebrief: http://127.0.0.1:{port}  (profile: {profile})")
    if not (WEB_DIR / "index.html").exists():
        print("  API only: the front end is not built. Run `npm install` and `npm run build` in web/, "
              "or `npm start` there for the dev server.")
    # localhost only: with a live endpoint every generated brief costs money
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
