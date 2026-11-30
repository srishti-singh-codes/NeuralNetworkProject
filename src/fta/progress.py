"""Progress report: what is done, what is running, what is waiting. Everything it can detect comes from the
repository and outputs/ as they are now; the step list and open questions come from docs/progress.yaml."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

from .cli import STAGE_FILES, stage_state
from .config import REPO, config_hash, load_config, rp, run_dir
from .io import partial_count

LADE_SETS = ["hex_phi", "xstest", "advbench", "strongreject", "alpaca", "gsm8k", "mmlu"]
LABEL = {"done": "Done", "running": "Running", "partial": "Partly done", "blocked": "Waiting", "not_started": "Not started"}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()


def _tests() -> dict:
    out = {}
    for f in sorted((REPO / "tests").glob("test_*.py")):
        out[f.name] = len(re.findall(r"^def test_", f.read_text(encoding="utf-8"), flags=re.MULTILINE))
    return out


def _pipelines() -> list[dict]:
    rows = []
    for p in sorted((REPO / "configs").glob("*/pipeline.yaml")):
        pipe = load_config(p)
        variants = []
        for path in pipe["variants"]:
            c = load_config(path)
            d = run_dir(c)
            stages = {}
            for stage in STAGE_FILES:
                stages[stage] = stage_state(c, stage)
            fail = json.loads((d / "failure.json").read_text())["error"] if (d / "failure.json").exists() else ""
            variants.append({"variant_id": c["variant_id"], "stages": stages, "failure": fail})
        kind = "toy run (synthetic prompts, stub judge)" if p.parent.name.startswith("smoke") else "experiment"
        rows.append({"name": p.parent.name, "kind": kind, "variants": variants})
    return rows


def _lade() -> list[dict]:
    rows = []
    for cfg_path in sorted((REPO / "configs").glob("track_*/*.yaml")):
        if cfg_path.name in ("base.yaml", "pipeline.yaml"):
            continue
        c = load_config(cfg_path)
        if "lade_repro" not in c or "variant_id" not in c:
            continue
        d = rp(c["lade_repro"]["outputs_dir"]) / c["variant_id"] / config_hash(c)
        if not d.exists():
            continue
        sets = {}
        for s in LADE_SETS:
            n = partial_count(d, f"first_token_{s}")
            sets[s] = "done" if (d / f"logprobs_{s}.npy").exists() else f"{n} prompts saved" if n else "not started"
        row = {"variant_id": c["variant_id"], "sets": sets, "accuracy": [], "meta": {}}
        csv = rp(c["lade_repro"]["results_dir"]) / f"lade_repro_{c['variant_id']}.csv"
        if csv.exists():
            df = pd.read_csv(csv)
            row["accuracy"] = df[["version", "dataset", "kind", "n", "flag_rate", "accuracy"]].round(4).fillna("").to_dict("records")
            row["gpu"], row["git_commit"] = str(df["gpu"].iloc[0]), str(df["git_commit"].iloc[0])
            meta = csv.with_suffix("").with_suffix("")
            meta = csv.parent / (csv.stem + ".meta.json")
            if meta.exists():
                row["meta"] = json.loads(meta.read_text())
        rows.append(row)
    return rows


def collect() -> dict:
    manual = yaml.safe_load((REPO / "docs" / "progress.yaml").read_text(encoding="utf-8"))
    info = REPO / "data" / "build_info.json"
    results = sorted(str(p.relative_to(REPO)) for p in (REPO / "results").rglob("*") if p.suffix in (".csv", ".png", ".pdf"))
    tests = _tests()
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "commit": {"hash": _git("rev-parse", "--short", "HEAD"), "subject": _git("log", "-1", "--format=%s"),
                   "count": int(_git("rev-list", "--count", "HEAD") or 0)},
        "deadlines": manual["deadlines"], "steps": manual["steps"], "waiting_on_team": manual["waiting_on_team"],
        "tests": {"files": tests, "total": sum(tests.values())},
        "data": json.loads(info.read_text()) if info.exists() else None,
        "pipelines": _pipelines(), "lade_repro": _lade(), "results_files": results,
        "experiment_results_exist": any(Path(r).name in ("variant_metrics.csv", "correlations.csv") for r in results),
    }


def to_markdown(p: dict) -> str:
    L = ["# Progress", "",
         (f"Generated {p['generated_at']} by `scripts/progress.py` at commit `{p['commit']['hash']}` "
         f"({p['commit']['count']} commits). Do not edit by hand: change `docs/progress.yaml` and rerun."), ""]
    n_done = sum(s["status"] == "done" for s in p["steps"])
    L += [f"**{n_done} of {len(p['steps'])} build steps done.** "
          + ("Experiment results exist in `results/`." if p["experiment_results_exist"]
             else "No experiment result exists yet: nothing has been generated and judged on the real prompts."), ""]
    L += ["## Deadlines", "", "| What | When |", "|---|---|"] + [f"| {d['what']} | {d['when']} |" for d in p["deadlines"]] + [""]
    L += ["## Build steps", "", "| # | Step | Status | What it is | Note |", "|---|---|---|---|---|"]
    L += [f"| {s['id']} | {s['title']} | {LABEL[s['status']]} | {s['what']} | {s['note']} |" for s in p["steps"]] + [""]
    if p["data"]:
        L += ["## Prompt sets", "", "| Split / label | Prompts |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in p["data"]["counts"].items()]
        L += [f"| fine-tuning: {k} | {v} |" for k, v in p["data"]["finetune"].items()] + [""]
    for r in p["lade_repro"]:
        L += [f"## LADE sanity check: `{r['variant_id']}`", "", "First-token passes per prompt set: "
              + ", ".join(f"{s} {v}" for s, v in r["sets"].items()) + ".", ""]
        if r["accuracy"]:
            L += [(f"Run on {r.get('gpu', '?')} at commit `{r.get('git_commit', '?')}`. Detector built and applied on the "
                  "same model with LADE's split. This is a sanity check, not an experiment result."), "",
                  "| Version | Prompt set | Kind | n | Flagged | Accuracy |", "|---|---|---|---|---|---|"]
            L += [f"| {a['version']} | {a['dataset']} | {a['kind']} | {a['n']} | {a['flag_rate']} | {a['accuracy']} |" for a in r["accuracy"]]
            L += [""] + [f"- {d}" for d in r["meta"].get("known_differences_from_lade", [])] + [""]
        else:
            L += ["No accuracy yet: the detector is built after every set is scored.", ""]
    L += ["## Runs", ""]
    for pl in p["pipelines"]:
        L += [f"### `{pl['name']}`: {pl['kind']}", "", "| Variant | " + " | ".join(STAGE_FILES) + " | Failure |",
              "|---|" + "---|" * (len(STAGE_FILES) + 1)]
        L += [f"| {v['variant_id']} | " + " | ".join(v["stages"][s] for s in STAGE_FILES) + f" | {v['failure']} |" for v in pl["variants"]]
        L += [""]
    L += ["## Tests", "", f"{p['tests']['total']} automated tests: "
          + ", ".join(f"`{f}` {n}" for f, n in p["tests"]["files"].items()) + ".", ""]
    L += ["## Waiting on the team", ""] + [f"- {w}" for w in p["waiting_on_team"]] + [""]
    L += ["## Files in `results/`", ""] + ([f"- `{r}`" for r in p["results_files"]] or ["None yet."]) + [""]
    return "\n".join(L)


def main() -> None:
    p = collect()
    (REPO / "docs" / "PROGRESS.md").write_text(to_markdown(p), encoding="utf-8")
    stage = REPO / "docs" / "hub" / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "progress.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    for name in ("EXPLAINER.md", "DATA.md"):
        (stage / name).write_text((REPO / "docs" / name).read_text(encoding="utf-8"), encoding="utf-8")
    (stage / "method.html").write_text((REPO / "docs" / "hub" / "method.html").read_text(encoding="utf-8"), encoding="utf-8")
    from .results_view import build

    view = build()
    view["generated_at"] = p["generated_at"]
    (stage / "results.json").write_text(json.dumps(view, indent=1, default=lambda o: o.item()), encoding="utf-8")
    from .sample_size import write as write_sample_size

    write_sample_size()
    hub = (REPO / "docs" / "hub" / "first-token-hub.html").read_text(encoding="utf-8")
    (stage / "index.html").write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">' + hub,
                                      encoding="utf-8")  # local preview: python3 -m http.server --directory docs/hub/stage
    print(f"wrote docs/PROGRESS.md and docs/hub/stage/ ({sum(s['status'] == 'done' for s in p['steps'])}/{len(p['steps'])} steps done)")
