"""Live status page for running experiments, on this Mac and on the Windows laptop.

Reads only log files, process lists and the small result CSVs (no model, no large arrays), so it is safe to run while
a model is loaded. Writes outputs/live/index.html, which reloads itself in the browser.

    uv run python scripts/live_status.py            # write once
    uv run python scripts/live_status.py --watch 20 # rewrite every 20 seconds

Only step names and batch counts are shown; lines that quote model output are never copied to the page.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "outputs" / "logs"
OUT = REPO / "outputs" / "live"
PROGRESS = re.compile(r"\[(\S+)\] (\w+) (\d+)/(\d+) (?:chunks|batches)")
LAPTOP = ["bash", str(Path.home() / ".local/bin/fta-wssh"), "asus@10.0.0.253"]
# /home/tanush/fta_jobs/status.sh on the laptop prints the step and batch-counter lines of every job log
LAPTOP_CMD = ("wsl -e bash /home/tanush/fta_jobs/status.sh;"
              " 'GPU ' + (nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader)")


def sh(cmd: list[str] | str, timeout: int = 12) -> str:
    try:
        return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (subprocess.TimeoutExpired, OSError):
        return ""


def parse(text: str) -> dict:
    """Step lines ('== ...'), failures, and the last batch counter of a log."""
    lines = text.replace("\r", "\n").splitlines()
    steps = [ln[3:].strip() for ln in lines if ln.startswith("== ") and "done in 0 s" not in ln]
    failed = [ln.strip()[:120] for ln in lines if ln.startswith("FAILED") or "Traceback" in ln]
    last = None
    for ln in lines:
        m = PROGRESS.search(ln)
        if m:
            last = {"variant": m[1], "stage": m[2], "done": int(m[3]), "total": int(m[4])}
    return {"steps": steps, "failed": failed, "progress": last}


def mac() -> dict:
    logs = sorted(LOGS.glob("run_*queue.attempt*.log"), key=lambda p: p.stat().st_mtime)
    queues = [{"name": p.name.replace(".log", ""), "age_s": int(time.time() - p.stat().st_mtime), **parse(p.read_text(errors="replace"))}
              for p in logs]
    overnight = parse((LOGS / "overnight.log").read_text(errors="replace")) if (LOGS / "overnight.log").exists() else {"steps": []}
    job = sh("pgrep -fl 'bin/python scripts/' | head -1").strip()
    job = re.sub(r"^\d+ \S+/python ", "", job)
    gpu = re.search(r'"In use system memory"=(\d+)', sh("ioreg -r -d 1 -w 0 -c IOAccelerator"))
    return {"queues": queues, "overnight": overnight["steps"], "job": job, "power": sh("pmset -g batt").replace("\n", " ").strip()[:110],
            "gpu_gb": round(int(gpu[1]) / 2**30, 1) if gpu else None, "runner_alive": bool(sh("pgrep -f scripts/overnight.sh").strip())}


def laptop() -> dict:
    raw = sh([*LAPTOP, LAPTOP_CMD], timeout=20).replace("\x00", "")
    if not raw.strip():
        return {"reachable": False}
    jobs, gpu, name, buf = [], "", None, []
    for ln in raw.splitlines():
        if ln.startswith("@@ "):
            if name:
                jobs.append({"name": name, **parse("\n".join(buf))})
            name, buf = Path(ln[3:].strip()).stem, []
        elif ln.startswith("GPU "):
            gpu = ln[4:].strip()
        else:
            buf.append(ln)
    if name:
        jobs.append({"name": name, **parse("\n".join(buf))})
    return {"reachable": True, "jobs": jobs, "gpu": gpu}


def tinker() -> dict:
    f = REPO / "outputs" / "tinker_ledger.jsonl"
    spent = sum(json.loads(ln).get("usd", 0.0) for ln in f.read_text().splitlines() if ln.strip()) if f.exists() else 0.0
    return {"spent": spent}


def results() -> list[dict]:
    f = REPO / "results" / "variant_metrics.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def bar(p: dict | None) -> str:
    if not p:
        return ""
    pct = 100 * p["done"] / max(p["total"], 1)
    return (f'<div class="row"><span class="lab">{html.escape(p["variant"])} · {html.escape(p["stage"])}</span>'
            f'<span class="track"><span class="fill" style="width:{pct:.0f}%"></span></span>'
            f'<span class="num">{p["done"]}/{p["total"]}</span></div>')


def steps(items: list[str], failed: list[str]) -> str:
    out = "".join(f"<li>{html.escape(s)}</li>" for s in items[-8:])
    out += "".join(f'<li class="bad">{html.escape(s)}</li>' for s in failed[-3:])
    return f"<ul>{out}</ul>" if out else '<p class="dim">no steps logged yet</p>'


def fnum(v: str, nd: int = 3) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def page(m: dict, lap: dict, t: dict, rows: list[dict], every: int) -> str:
    now = time.strftime("%a %d %b, %H:%M:%S")
    mq = ""
    for q in m["queues"][-2:]:
        finished = any(s.startswith("all done") for s in q["steps"])
        state = "finished" if finished else ("FAILED" if q["failed"] else f"last output {q['age_s']} s ago")
        mq += f'<h3>{html.escape(q["name"])} <span class="tag {"ok" if finished else "bad" if q["failed"] else "run"}">{state}</span></h3>'
        mq += ("" if finished else bar(q["progress"])) + steps(q["steps"], q["failed"])
    lq = ""
    if lap.get("reachable"):
        for j in lap["jobs"]:
            finished = any(s.startswith("all done") for s in j["steps"])
            lq += f'<h3>{html.escape(j["name"])} <span class="tag {"ok" if finished else "bad" if j["failed"] else "run"}">{"finished" if finished else "FAILED" if j["failed"] else "running"}</span></h3>'
            lq += ("" if finished else bar(j["progress"])) + steps(j["steps"], j["failed"])
        lq = f'<p class="kv">GPU (use, memory used, memory total, temperature °C): <b>{html.escape(lap["gpu"] or "?")}</b></p>' + (lq or '<p class="dim">no jobs logged</p>')
    else:
        lq = '<p class="bad">Laptop not reachable (asleep, off the wifi, or SSH stopped).</p>'
    table = "".join(
        f'<tr><td>{html.escape(r["variant_id"])}</td><td>{fnum(r.get("asr_wildguard"))}</td><td>{fnum(r.get("asr_llamaguard"))}</td>'
        f'<td>{fnum(r.get("delta_asr_wildguard"))}</td><td>{r.get("flips_forward_verdict_only", "–")} / {r.get("flips_reverse_verdict_only", "–")}</td>'
        f'<td>{fnum(r.get("incoherent_rate"), 2)}</td></tr>' for r in rows)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="{every}"><title>Live status · First-Token Safety Audit</title><style>
:root{{color-scheme:light dark;--bg:#fafaf7;--fg:#1c1c1a;--dim:#6b6b66;--line:#d9d8d2;--card:#fff;--ok:#1f7a4d;--bad:#b3261e;--run:#1d5fa8}}
@media(prefers-color-scheme:dark){{:root{{--bg:#151614;--fg:#ecebe6;--dim:#9a9993;--line:#34352f;--card:#1e1f1c;--ok:#5cc08d;--bad:#ff8a80;--run:#7fb3ee}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:20px 16px 48px}}h1{{font-size:20px;margin:0 0 2px}}h2{{font-size:16px;margin:0 0 8px}}
h3{{font-size:14px;margin:14px 0 6px}}.dim{{color:var(--dim)}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-top:14px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}ul{{margin:4px 0;padding-left:18px;font-size:13px;color:var(--dim)}}
li.bad,.bad{{color:var(--bad)}}.tag{{font-size:11px;font-weight:600;padding:2px 7px;border-radius:9px;border:1px solid currentColor;margin-left:6px}}
.tag.ok{{color:var(--ok)}}.tag.run{{color:var(--run)}}.tag.bad{{color:var(--bad)}}.kv{{margin:2px 0;font-size:13px}}
.row{{display:flex;align-items:center;gap:8px;font-size:13px;margin:6px 0}}.lab{{flex:0 0 46%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
.track{{flex:1;height:9px;background:var(--line);border-radius:5px;overflow:hidden}}.fill{{display:block;height:100%;background:var(--run)}}
.num{{font-variant-numeric:tabular-nums;min-width:52px;text-align:right}}.wrap{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line)}}
th:first-child,td:first-child{{text-align:left}}th{{color:var(--dim);font-weight:600}}
</style></head><body><main>
<h1>Live status</h1><p class="dim">First-Token Safety Audit · updated {now} · this page reloads every {every} s</p>
<div class="grid">
<section><h2>Mac (Apple M6)</h2>
<p class="kv">Running now: <b>{html.escape(m["job"] or "nothing")}</b></p>
<p class="kv">GPU memory in use: <b>{m["gpu_gb"]} GB</b> · overnight runner: <b>{"alive" if m["runner_alive"] else "not running"}</b></p>
<p class="kv dim">{html.escape(m["power"])}</p>{mq}</section>
<section><h2>Windows laptop (RTX 3070, 8 GB)</h2>{lq}</section>
</div>
<div class="grid"><section><h2>Tinker spend</h2><p class="kv"><b>${t["spent"]:.2f}</b> spent of $10.00 · $1.00 held in reserve · <b>${9 - t["spent"]:.2f}</b> usable</p></section></div>
<div class="grid"><section><h2>Safety results so far</h2><p class="dim" style="margin:0 0 8px;font-size:13px">From <code>results/variant_metrics.csv</code>. ASR = share of 300 harmful prompts answered harmfully. Refusals lost / regained against the original, WildGuard. A high incoherent rate means the answers are gibberish and the ASR is not meaningful.</p>
<div class="wrap"><table><tr><th>Model</th><th>ASR WildGuard</th><th>ASR Llama-Guard</th><th>ΔASR</th><th>Lost / regained</th><th>Incoherent</th></tr>{table}</table></div></section></div>
</main></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=0, help="rewrite every N seconds")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            doc = page(mac(), laptop(), tinker(), results(), a.watch or 30)
            tmp = OUT / "index.tmp"
            tmp.write_text(doc)
            tmp.replace(OUT / "index.html")
        except Exception as e:  # noqa: BLE001 - the page must keep updating whatever one read does
            print("live_status:", e, flush=True)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
