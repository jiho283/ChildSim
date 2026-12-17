"""M4 - zero-shot transfer eval on the held-out ToM battery (P1-P7).

The battery never entered training; here we answer it zero-shot with the (trained) policy
on a BARE prompt and score it with the project's canonical Mode-C scorer. The headline is
emergence (P1-P7 read down toward E[p,b]) vs dissociation (conversation got younger but
P1-P7 stays adult). Reuses generate.generate_probes + the tom_probe_eval.py CLI verbatim.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPTS))
import generate  # noqa: E402


def battery_terms(battery_path: str, lang: str = "eng") -> list[str]:
    """Scenario+question strings of every battery item — the contamination blocklist the
    rollout's adult simulator must avoid (keeps the battery held out)."""
    p = Path(battery_path)
    if not p.exists():
        return []
    bat = json.loads(p.read_text(encoding="utf-8"))
    terms = []
    for probe in bat.get("probes", []):
        for item in probe.get("items", []):
            for k in (f"scenario_{lang}", "scenario_en", f"question_{lang}", "question_en"):
                if item.get(k):
                    terms.append(item[k])
    return terms


def transfer_eval(cfg, child_backend, model_label: str, step: int | None = None) -> dict:
    """Generate zero-shot P1-P7 responses per bin and score each with tom_probe_eval.py.
    Returns {bin: {responses, returncode, report_tail}}. Skips gracefully if the battery
    is absent."""
    bat_path = Path(cfg.battery_path)
    if not bat_path.exists():
        print(f"[eval] battery {bat_path} missing -> transfer eval skipped")
        return {}
    battery = json.loads(bat_path.read_text(encoding="utf-8"))

    tag = f"step{step}" if step is not None else "final"
    out_dir = Path(cfg.out_dir) / "transfer" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # Mode C is not administrable below 36 months (battery _meta.valid_bins); skip those bins.
    valid = set((battery.get("_meta") or {}).get("valid_bins") or cfg.bins)
    ipt = getattr(cfg, "eval_items_per_template", 0) or None
    judge = getattr(cfg, "eval_judge", "mock")
    judge_backend = getattr(cfg, "eval_judge_backend", "gemini")
    for age_bin in cfg.bins:
        if age_bin not in valid:
            results[age_bin] = {"skipped": f"bin not in battery valid_bins {sorted(valid)}"}
            continue
        # strategy 'baseline' = bare role-play prompt (NOT trained on the battery).
        # items_per_template: the Exp-7 shape (every template x N items; items ARE the replicates).
        rows = generate.generate_probes(
            child_backend, battery, age_bin, cfg.lang, strategy="baseline",
            model_label=model_label, mock_bin=(age_bin if child_backend.name == "mock" else None),
            reps=cfg.eval_reps, seed=cfg.seed, items_per_template=ipt)
        resp = out_dir / f"probes_{age_bin}.jsonl"
        resp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
        jout = out_dir / f"score_{age_bin}.json"
        cmd = [sys.executable, str(_SCRIPTS / "tom_probe_eval.py"),
               "--responses", str(resp), "--battery", str(bat_path),
               "--target-bin", age_bin, "--judge", judge, "--by-template", "--json-out", str(jout)]
        if judge == "llm":
            cmd += ["--judge-backend", judge_backend]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        tail = "\n".join((proc.stdout or proc.stderr).strip().splitlines()[-6:])
        rec = {"responses": str(resp), "n_rows": len(rows), "judge": judge,
               "returncode": proc.returncode, "report_tail": tail, "score_json": str(jout)}
        if jout.exists():
            try:
                sc = json.loads(jout.read_text(encoding="utf-8"))
                r = sc.get("result", {})
                rec.update({"estimated_bin": r.get("estimated_tom_bin"), "gap": r.get("estimated_minus_target_bins"),
                            "gap_ci": (sc.get("bootstrap") or {}).get("gap_ci"),
                            "per_probe": {x["probe"]: round(x["observed"], 3) for x in r.get("per_probe", [])}})
            except Exception:  # noqa: BLE001
                pass
        results[age_bin] = rec
        print(f"  [eval {tag}] {age_bin}: n={len(rows)} judge={judge} est={rec.get('estimated_bin')} "
              f"gap={rec.get('gap')} rc={proc.returncode}")
    return results
