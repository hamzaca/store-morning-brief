"""Self-contained HTML report (no CDN, opens offline): KPIs, comparison table,
cost-quality Pareto chart, cost by agent, significance vs baseline, judge
calibration and a brief explorer."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#db2777", "#ca8a04", "#4b5563"]
ROLE_COLORS = {"sales": "#2563eb", "inventory": "#0891b2", "staffing": "#16a34a", "context": "#84cc16",
               "investigator": "#9333ea", "writer": "#ea580c", "critic": "#db2777"}


def esc(x: Any) -> str:
    return html.escape(str(x))


def money(x: float | None, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"${x:,.{digits}f}"


def pct(x: float | None, digits: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.{digits}f}%"


def num(x: float | None, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{digits}f}"


def quality(s: dict) -> float:
    return s["judge_overall"] if s.get("judge_overall") is not None else 1 + 4 * s["recall"]


def recommend(summary: dict) -> str | None:
    cfgs = summary["configs"]
    base = cfgs.get(summary["baseline"])
    if not base:
        return None
    ok = [n for n in summary["pareto"]
          if quality(cfgs[n]) >= quality(base) - 0.15 and cfgs[n]["recall"] >= base["recall"] - 0.05]
    return min(ok, key=lambda n: cfgs[n]["cost_per_brief"]) if ok else summary["baseline"]


def color_of(summary: dict, name: str) -> str:
    base = [n for n in summary["configs"] if not n.endswith("(rerun)")]
    root = name.replace(" (rerun)", "")
    return PALETTE[base.index(root) % len(PALETTE)] if root in base else "#9ca3af"


def pareto_svg(summary: dict) -> str:
    cfgs = summary["configs"]
    names = [n for n in cfgs if not n.endswith("(rerun)")]
    W, H, L, R, T, B = 680, 340, 64, 190, 20, 48
    xs = [cfgs[n]["cost_per_brief"] for n in names]
    ys = [quality(cfgs[n]) for n in names]
    xmin, xmax = 0.0, max(xs) * 1.12 or 1
    ymin = max(1.0, math.floor((min(ys) - 0.3) * 2) / 2)
    ymax = min(5.0, math.ceil((max(ys) + 0.2) * 2) / 2)
    if ymax - ymin < 0.5:
        ymax = ymin + 0.5
    px = lambda x: L + (x - xmin) / (xmax - xmin) * (W - L - R)
    py = lambda y: H - B - (y - ymin) / (ymax - ymin) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Cost versus quality">']
    for i in range(6):
        y = ymin + (ymax - ymin) * i / 5
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{py(y):.1f}" y2="{py(y):.1f}" class="grid"/>'
                   f'<text x="{L - 8}" y="{py(y) + 4:.1f}" class="tick" text-anchor="end">{y:.1f}</text>')
        x = xmin + (xmax - xmin) * i / 5
        out.append(f'<text x="{px(x):.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">${x:.4f}</text>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" class="axis" text-anchor="middle">cost per brief (USD)</text>')
    ylab = "judge overall (1-5)" if any(cfgs[n].get("judge_overall") is not None for n in names) else "1 + 4 x recall"
    out.append(f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" class="axis" text-anchor="middle">{ylab}</text>')
    front = sorted((n for n in names if n in summary["pareto"]), key=lambda n: cfgs[n]["cost_per_brief"])
    if len(front) > 1:
        pts = " ".join(f"{px(cfgs[n]['cost_per_brief']):.1f},{py(quality(cfgs[n])):.1f}" for n in front)
        out.append(f'<polyline points="{pts}" class="front"/>')
    for n in names:
        c = color_of(summary, n)
        i = names.index(n)
        x, y = px(cfgs[n]["cost_per_brief"]), py(quality(cfgs[n]))
        ring = ' stroke="#111" stroke-width="2"' if n in summary["pareto"] else ""
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{c}"{ring}><title>{esc(n)}: '
                   f'{money(cfgs[n]["cost_per_brief"], 5)}, quality {quality(cfgs[n]):.2f}</title></circle>')
        out.append(f'<rect x="{W - R + 14}" y="{T + 6 + i * 20}" width="10" height="10" rx="2" fill="{c}"/>'
                   f'<text x="{W - R + 30}" y="{T + 15 + i * 20}" class="legend">{esc(n)}</text>')
    out.append("</svg>")
    return "".join(out)


def role_bars_svg(summary: dict) -> str:
    cfgs = summary["configs"]
    names = list(cfgs)
    roles = [r for r in ROLE_COLORS if any(cfgs[n]["cost_by_role"].get(r) for n in names)]
    W, rowh, L, R = 680, 30, 190, 70
    H = 30 + rowh * len(names) + 30
    mx = max((sum(cfgs[n]["cost_by_role"].values()) / max(cfgs[n]["n"], 1) for n in names), default=1) or 1
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Cost per brief by agent">']
    for i, n in enumerate(names):
        y = 16 + i * rowh
        out.append(f'<text x="{L - 10}" y="{y + 15}" class="tick" text-anchor="end">{esc(n)}</text>')
        x = L
        total = 0.0
        for r in roles:
            v = cfgs[n]["cost_by_role"].get(r, 0) / max(cfgs[n]["n"], 1)
            w = v / mx * (W - L - R)
            total += v
            if w > 0.3:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="20" fill="{ROLE_COLORS[r]}">'
                           f'<title>{esc(n)} / {r}: {money(v, 5)} per brief</title></rect>')
            x += w
        out.append(f'<text x="{x + 6:.1f}" y="{y + 15}" class="tick">{money(total, 4)}</text>')
    ly = 22 + rowh * len(names)
    for j, r in enumerate(roles):
        lx = 20 + j * 92
        out.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" rx="2" fill="{ROLE_COLORS[r]}"/>'
                   f'<text x="{lx + 14}" y="{ly + 9}" class="legend">{r}</text>')
    out.append("</svg>")
    return "".join(out)


def _cache_kpi(cfgs: dict, rec: str) -> tuple[str, str, str]:
    rr = cfgs.get(f"{rec} (rerun)")
    r = cfgs[rec]
    if rr:
        return ("Refresh, same inputs", money(rr["cost_per_brief"], 5),
                f"warm caches: {pct(rr['llm_cache_hit_rate'])} of LLM calls served from cache (cold: {money(r['cost_per_brief'], 5)})")
    return ("Saved by caches", money(r["saved_total"], 4),
            f"{pct(r['llm_cache_hit_rate'])} LLM calls, {pct(r['tool_cache_hit_rate'])} tool calls served from cache")


def sig(t: dict | None, fmt=num) -> str:
    if not t:
        return "–"
    star = " ✱" if t["p_value"] < 0.05 else ""
    return (f'<span class="{"pos" if t["diff"] > 0 else "neg" if t["diff"] < 0 else ""}">{t["diff"]:+.3f}</span>'
            f' <span class="muted">[{t["ci_low"]:+.3f}, {t["ci_high"]:+.3f}] p={t["p_value"]:.3f}{star}</span>')


def write_report(run_dir: Path, summary: dict, runs: dict[str, list[dict]]) -> Path:
    cfgs = summary["configs"]
    meta = summary.get("meta", {})
    base_name = summary["baseline"]
    base = cfgs.get(base_name)
    rec = recommend(summary)
    proj = summary["projection"]

    kpis = []
    if rec and base:
        r = cfgs[rec]
        save = 1 - r["cost_per_brief"] / base["cost_per_brief"] if base["cost_per_brief"] else 0
        kpis = [
            ("Recommended config", esc(rec), "cheapest Pareto config within 0.15 judge points and 5 recall points of the baseline"),
            ("Cost vs " + esc(base_name), f"−{save * 100:.0f}%" if save > 0 else f"+{-save * 100:.0f}%",
             f"{money(r['cost_per_brief'], 5)} vs {money(base['cost_per_brief'], 5)} per brief"),
            ("Quality", f"{quality(r):.2f} / 5", f"baseline {quality(base):.2f} · recall {pct(r['recall'])} vs {pct(base['recall'])}"),
            (f"Monthly at {proj['stores']:,} stores", money(r["cost_month_projection"], 0),
             f"baseline {money(base['cost_month_projection'], 0)}"),
            _cache_kpi(cfgs, rec),
        ]
    kpi_html = "".join(f'<div class="kpi"><div class="kl">{k}</div><div class="kv">{v}</div><div class="ks">{s}</div></div>'
                       for k, v, s in kpis)

    rows = []
    for n, s in cfgs.items():
        pw = s.get("pairwise")
        pw_html = (f'<span class="pos">{pct(pw["win"])}</span> / {pct(pw["tie"])} / <span class="neg">{pct(pw["loss"])}</span>'
                   if pw else '<span class="muted">baseline</span>' if n == base_name else "–")
        ci = s.get("judge_overall_ci")
        rows.append(
            f'<tr class="{"rec" if n == rec else "rerun" if n.endswith("(rerun)") else ""}"><td><span class="dot" style="background:{color_of(summary, n)}"></span>'
            f'<b>{esc(n)}</b>{" ★" if n in summary["pareto"] else ""}</td>'
            f'<td>{pct(s["recall"])}<div class="muted">{pct(s["recall_ci"][0])}–{pct(s["recall_ci"][1])}</div></td>'
            f'<td>{pct(s["precision"])}</td><td>{pct(s["top_priority_hit"])}</td><td>{pct(s["numeric_faithfulness"])}</td>'
            f'<td>{num(s["judge_overall"])}<div class="muted">{num(ci[0]) + "–" + num(ci[1]) if ci else ""}</div></td>'
            f'<td>{pw_html}</td>'
            f'<td><b>{money(s["cost_per_brief"], 5)}</b><div class="muted">{num(s["llm_calls_per_brief"], 1)} calls</div></td>'
            f'<td>{money(s["cost_month_projection"], 0)}</td>'
            f'<td>{pct(s["llm_cache_hit_rate"])}<div class="muted">tools {pct(s["tool_cache_hit_rate"])}</div></td>'
            f'<td>{s["escalations"]}<div class="muted">{s["invalid_outputs"]} invalid</div></td>'
            f'<td>{num(s["latency_p50_ms"] / 1000, 1)}s<div class="muted">p95 {num(s["latency_p95_ms"] / 1000, 1)}s</div></td></tr>')

    sig_rows = []
    for n, s in cfgs.items():
        vb = s.get("vs_baseline")
        if not vb or n.endswith("(rerun)"):
            continue
        sig_rows.append(f'<tr><td><b>{esc(n)}</b></td><td>{sig(vb.get("recall"))}</td><td>{sig(vb.get("judge_overall"))}</td>'
                        f'<td>{num(vb["cost_ratio"], 2) + "×" if vb.get("cost_ratio") is not None else "–"}</td>'
                        f'<td>{pct(s["pairwise"]["position_consistency"]) if s.get("pairwise") else "–"}</td></tr>')

    cal = summary.get("judge_calibration", {})
    jc = summary.get("judge_cost", {})

    # data for the explorer
    explorer = {}
    for name, rs in runs.items():
        for r in rs:
            explorer.setdefault(f'{r["store_id"]} · {r["brief_date"]}', {})[name] = {
                "brief": r["brief"], "gt": r["ground_truth"], "metrics": r["metrics"], "judge": r.get("judge"),
                "cost": r["cost"]["cost_usd"], "calls": r["cost"]["calls"], "events": r["cost"]["events"],
                "agents": [{"role": a["role"], "model": a["model"], "ok": a["ok"], "escalated": a["escalated"],
                            "steps": len(a["steps"]), "tools": sum(len(s.get("tool_calls", [])) for s in a["steps"])}
                           for a in r.get("agents", [])]}
    data = json.dumps(explorer, default=str).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Store Morning Brief · benchmark report</title>
<style>
:root{{--bg:#f6f7f9;--card:#fff;--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--accent:#2563eb;--pos:#15803d;--neg:#b91c1c}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
header{{background:#0f172a;color:#fff;padding:28px 32px 24px}} header h1{{margin:0;font-size:22px;letter-spacing:-.01em}}
header p{{margin:6px 0 0;color:#cbd5e1}} .pill{{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:999px;padding:2px 10px;margin:8px 6px 0 0;font-size:12px;color:#e2e8f0}}
main{{max-width:1240px;margin:0 auto;padding:24px 32px 64px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:-44px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
.kl{{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}} .kv{{font-size:24px;font-weight:650;margin:2px 0}} .ks{{font-size:12px;color:var(--muted)}}
section{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;margin-top:18px}}
h2{{font-size:16px;margin:0 0 4px}} .sub{{color:var(--muted);margin:0 0 14px;font-size:13px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th{{text-align:left;font-weight:600;color:var(--muted);font-size:12px;border-bottom:1px solid var(--line);padding:8px 8px}}
td{{border-bottom:1px solid var(--line);padding:9px 8px;vertical-align:top}} tr.rec td{{background:#eff6ff}}
tr.rerun td{{color:#6b7280;background:#fafafa}} tr.rerun td:first-child{{padding-left:24px}}
.muted{{color:var(--muted);font-size:12px}} .pos{{color:var(--pos);font-weight:600}} .neg{{color:var(--neg);font-weight:600}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:7px}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}} @media(max-width:980px){{.grid2{{grid-template-columns:1fr}}}}
.chart{{width:100%;height:auto}} .chart .grid{{stroke:#eef0f3}} .chart .tick{{fill:#6b7280;font-size:11px}} .chart .axis{{fill:#374151;font-size:12px}}
.chart .legend{{fill:#374151;font-size:12px}} .chart .front{{fill:none;stroke:#111;stroke-dasharray:4 4;stroke-width:1.5}}
.cal{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}} .cal div{{border:1px solid var(--line);border-radius:10px;padding:12px}}
.cal b{{font-size:20px;display:block}}
select{{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:#fff;margin-right:8px}}
.ex{{display:grid;grid-template-columns:2fr 1fr;gap:18px;margin-top:14px}} @media(max-width:980px){{.ex{{grid-template-columns:1fr}}}}
.act{{border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:8px}} .act .t{{font-weight:600}}
.tag{{display:inline-block;font-size:11px;border-radius:6px;padding:1px 7px;margin-right:6px;background:#f1f5f9;color:#334155}}
.hit{{background:#dcfce7;color:#166534}} .miss{{background:#fee2e2;color:#991b1b}}
.note{{font-size:12px;color:var(--muted);margin-top:10px}} code{{background:#f1f5f9;padding:1px 5px;border-radius:5px}}
</style></head><body>
<header><h1>Store Morning Brief: multi-agent benchmark</h1>
<p>{meta.get("n_store_days", "?")} store-days × {len(cfgs)} configs · baseline <b>{esc(base_name)}</b> · {esc(meta.get("created", ""))}</p>
<span class="pill">profile: {esc(meta.get("profile"))}</span>{f'<span class="pill">endpoint: {esc(meta["endpoint"])}</span>' if meta.get("endpoint") else ""}<span class="pill">small: {esc(meta.get("models", {}).get("small"))}</span>
<span class="pill">large: {esc(meta.get("models", {}).get("large"))}</span><span class="pill">judge: {esc(meta.get("models", {}).get("judge"))}</span>
<span class="pill">judge cost: {money(jc.get("cost_usd"), 4)} ({jc.get("calls", 0)} calls, {pct(jc.get("cache_hit_rate"))} cached)</span>
</header>
<main>
<div class="kpis">{kpi_html}</div>

<section><h2>Configs compared</h2>
<p class="sub">Recall, precision and top-priority are measured against the injected ground truth. Numbers = share of quoted quantities found in tool outputs.
Judge = mean of 5 rubric dimensions. W/T/L = pairwise vs baseline, both orders. ★ = on the cost-quality Pareto front.
Grey "(rerun)" rows replay the same store-days with warm caches (an intraday refresh with unchanged inputs).</p>
<table><thead><tr><th>Config</th><th>Recall</th><th>Precision</th><th>Top prio.</th><th>Numbers</th><th>Judge</th><th>W / T / L</th>
<th>$ / brief</th><th>Month</th><th>Cache hits</th><th>Escal.</th><th>Latency</th></tr></thead><tbody>{"".join(rows)}</tbody></table></section>

<div class="grid2">
<section><h2>Cost vs quality</h2><p class="sub">Dashed line: Pareto front. Up and to the left is better.</p>{pareto_svg(summary)}</section>
<section><h2>Where the money goes</h2><p class="sub">Mean cost per brief, split by agent.</p>{role_bars_svg(summary)}</section>
</div>

<section><h2>Is the difference real? (paired vs {esc(base_name)})</h2>
<p class="sub">Mean difference on the same store-days, 95% bootstrap CI, sign-flip permutation p-value. ✱ = p &lt; 0.05.</p>
<table><thead><tr><th>Config</th><th>Δ recall</th><th>Δ judge overall</th><th>Cost ratio</th><th>Judge position consistency</th></tr></thead>
<tbody>{"".join(sig_rows) or '<tr><td colspan="5" class="muted">only one config</td></tr>'}</tbody></table></section>

<section><h2>Can we trust the judge?</h2><p class="sub">Agreement between the LLM judge and things we know for sure.</p>
<div class="cal">
<div><span class="muted">Judge coverage vs true recall (Spearman)</span><b>{num(cal.get("spearman_coverage_vs_recall"))}</b></div>
<div><span class="muted">Judge faithfulness vs number check (Spearman)</span><b>{num(cal.get("spearman_faithfulness_vs_numeric"))}</b></div>
<div><span class="muted">Pairwise verdicts stable when A/B swapped</span><b>{pct(cal.get("pairwise_position_consistency"))}</b></div>
<div><span class="muted">Briefs judged</span><b>{cal.get("n", 0)}</b></div></div>
<p class="note">Add human grades in <code>to_label.csv</code> and run <code>storebrief calibrate --run {esc(run_dir.name)} --labels to_label.csv</code> for kappa vs people.</p></section>

<section><h2>Brief explorer</h2><p class="sub">Read any brief, see which ground-truth issues it caught, what the judge said and what it cost.</p>
<select id="sd"></select><select id="cf"></select>
<div class="ex"><div id="brief"></div><div id="side"></div></div></section>
</main>
<script>
const D={data};
const sd=document.getElementById('sd'),cf=document.getElementById('cf');
const e=s=>String(s??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
Object.keys(D).forEach(k=>sd.add(new Option(k,k)));
function fillCfg(){{const v=cf.value;cf.innerHTML='';Object.keys(D[sd.value]).forEach(k=>cf.add(new Option(k,k)));if([...cf.options].some(o=>o.value===v))cf.value=v;show();}}
function show(){{const r=D[sd.value][cf.value];const b=r.brief;let h='';
 if(!b){{h='<p class="neg">No brief produced.</p>';}}else{{h+='<p><b>'+e(b.headline)+'</b></p>';
  b.actions.forEach(a=>{{const hit=r.gt.some(g=>g.type===a.issue_type&&(!g.sku||g.sku===a.sku));
   h+='<div class="act"><div><span class="tag">#'+a.priority+'</span><span class="tag">'+e(a.issue_type)+(a.sku?' · '+e(a.sku):'')+'</span><span class="tag">'+e(a.owner)+'</span>'+(hit?'<span class="tag hit">matches ground truth</span>':'')+'</div><div class="t">'+e(a.action)+'</div><div class="muted">'+e(a.why)+'</div></div>';}});}}
 document.getElementById('brief').innerHTML=h;
 let s='<p><b>Ground truth</b></p>';r.gt.forEach(g=>{{const f=!r.metrics.missed.includes(g.type+':'+(g.sku||'-'));s+='<div><span class="tag '+(f?'hit':'miss')+'">'+(f?'found':'missed')+'</span>'+e(g.type)+(g.sku?' · '+e(g.sku):'')+' <span class="muted">sev '+g.severity+'</span></div>';}});
 if(!r.gt.length)s+='<div class="muted">no injected issue</div>';
 if(r.judge){{s+='<p><b>Judge</b> '+r.judge.overall.toFixed(2)+'/5</p><div class="muted">faith '+r.judge.faithfulness+' · cov '+r.judge.coverage+' · act '+r.judge.actionability+' · prio '+r.judge.prioritization+' · conc '+r.judge.concision+'</div><p class="muted">'+e(r.judge.rationale)+'</p>';}}
 s+='<p><b>Cost</b> $'+r.cost.toFixed(5)+' · '+r.calls+' LLM calls</p>';
 s+='<div class="muted">'+r.agents.map(a=>e(a.role)+' → '+e(a.model)+(a.escalated?' (escalated)':'')+(a.ok?'':' ✗')+' · '+a.tools+' tool calls').join('<br>')+'</div>';
 if(r.events.length)s+='<p class="muted">'+r.events.map(e).join('<br>')+'</p>';
 document.getElementById('side').innerHTML=s;}}
sd.onchange=fillCfg;cf.onchange=show;fillCfg();
</script></body></html>"""
    path = run_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
