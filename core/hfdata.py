"""Per-instance correctness from the Open LLM Leaderboard archive.

WHY THIS FILE EXISTS: finding this data took a search. Do not repeat it.

    v2  open-llm-leaderboard/<org>__<model>-details   gated: auto -> HTTP 401
                                                      needs an HF token
    v1  open-llm-leaderboard-old/details_<org>__<model>
                                                      NOT gated -> HTTP 200, free

v1 is not the fallback, it is the better source: 7143 models with results, versus
24 and 9 in the papers that measure error correlation. Parquet columns include
`acc` (per-question correctness), `example`, `gold`, `predictions`.

Benchmarks in v1: arc:challenge, hellaswag, hendrycksTest-* (MMLU, 57 subjects),
truthfulqa:mc, winogrande, gsm8k.

Everything is cached under .cache/ as compact JSON — bits plus provenance — so a
model-task pair is downloaded once, ever. Raw parquet is discarded by default
(5-6 MB each); pass keep_raw=True if you need the text.
"""
import hashlib
import io
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(HERE, ".cache")
UA = {"User-Agent": "polygon1/hfdata"}
ORG_V1 = "open-llm-leaderboard-old"
TIMEOUT = 180

# Gotchas found the hard way on 2026-08-30, all still live:
#   1. some runs are truncated (10 rows instead of 1172) -> require full length
#   2. schema drifts across harness versions -> acc / acc_norm / metrics
#   3. `example` is formatted differently per run -> hashing it does NOT align;
#      align by position and VERIFY the question text matches
#   4. some models simply will not line up (3 of 7 in the pilot) -> drop loudly
# Truncated runs are the trap (10 rows instead of 1172). Rather than guess a
# per-task threshold, probe the newest few runs and keep whichever has the most
# rows — bounded at MAX_PROBE downloads per model-task.
MAX_PROBE = 3
MIN_ROWS_FLOOR = 40


def _get(url, timeout=TIMEOUT):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def _api(url):
    return json.loads(_get(url, 60))


def _cache_path(*parts):
    p = os.path.join(CACHE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _write_json(path, obj):
    """Atomic cache write. json.dump straight into the final path leaves a
    half-written file visible to any concurrent reader — that is not
    theoretical: a bulk prefetch of 1610 model-task pairs running alongside
    `run.py --verify` crashed the verify on a truncated cache file. Write to a
    sibling temp file and rename; rename is atomic within a filesystem."""
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _read_json(path):
    """Returns None instead of raising on a corrupt cache file, so one bad entry
    is re-downloaded rather than killing a 57-subject run."""
    try:
        return json.load(open(path))
    except (ValueError, OSError):
        return None


def repo_info(model, refresh=False):
    """Cached dataset metadata (the siblings list). PURELY a speed cache: a bulk
    run over 57 MMLU subjects would otherwise hit the API once per model-subject
    (1596 calls) for a listing that does not change. No effect on any number."""
    path = _cache_path("index", "info_" + model.replace("/", "__") + ".json")
    if os.path.exists(path) and not refresh:
        got = _read_json(path)
        if got is not None:
            return got
    info = _api("https://huggingface.co/api/datasets/%s" % details_repo(model))
    slim = {"gated": info.get("gated"),
            "siblings": [{"rfilename": s["rfilename"]} for s in info.get("siblings", [])]}
    _write_json(path, slim)
    return slim


def details_repo(model):
    """meta-llama/Llama-2-7b-hf -> open-llm-leaderboard-old/details_meta-llama__Llama-2-7b-hf"""
    return "%s/details_%s" % (ORG_V1, model.replace("/", "__"))


def list_models(refresh=False):
    """Every model with results in the v1 archive. Cached; ~7k entries."""
    path = _cache_path("index", "models_v1.json")
    if os.path.exists(path) and not refresh:
        got = _read_json(path)
        if got is not None:
            return got
    info = _api("https://huggingface.co/api/datasets/%s/results" % ORG_V1)
    files = [s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".json")]
    models = sorted({"/".join(f.split("/")[:2]) for f in files})
    _write_json(path, models)
    return models


def _norm_question(e):
    s = str(e)
    if "Question:" in s:
        s = s.split("Question:")[-1]
    return re.sub(r"\s+", " ", s).strip().lower()[:200]


def _to_float(v):
    """acc arrives as float, bool, or the STRINGS 'True'/'False' depending on the
    harness version. Coerce all of them; anything else is a hard error, never a
    silent zero."""
    out = []
    for x in v:
        if isinstance(x, bool):
            out.append(1.0 if x else 0.0)
        elif isinstance(x, str):
            t = x.strip().lower()
            if t in ("true", "1", "1.0"):
                out.append(1.0)
            elif t in ("false", "0", "0.0"):
                out.append(0.0)
            else:
                out.append(float(t))
        elif x is None:
            out.append(float("nan"))
        else:
            out.append(float(x))
    return np.asarray(out, dtype=float)


def _extract(table, task):
    if "acc" in table:
        acc = table["acc"]
    elif "acc_norm" in table:
        acc = table["acc_norm"]
    elif "mc1" in table:            # truthfulqa:mc — единственный верный вариант
        acc = table["mc1"]
    elif "metrics" in table:
        acc = [m.get("acc", m.get("acc_norm")) for m in table["metrics"]]
    else:
        return None, None
    acc = _to_float(np.asarray(acc, dtype=object).ravel())
    if len(acc) < MIN_ROWS_FLOOR:
        return None, None
    return acc, [_norm_question(e) for e in table["example"]]


def fetch(model, task="arc:challenge", refresh=False, keep_raw=False):
    """-> dict(acc=[0/1...], questions=[fingerprints], source=..., n=...) or None."""
    key = _cache_path("bits", task.replace(":", "_"), model.replace("/", "__") + ".json")
    if os.path.exists(key) and not refresh:
        got = _read_json(key)
        if got is not None:
            return got
    import pyarrow.parquet as pq

    repo = details_repo(model)
    try:
        info = repo_info(model)
    except Exception:
        return None
    if info.get("gated"):
        return None
    files = [s["rfilename"] for s in info.get("siblings", [])
             if task in s["rfilename"] and s["rfilename"].endswith(".parquet")]
    best = None
    for f in sorted(files, reverse=True)[:MAX_PROBE]:   # newest runs first
        raw = _get("https://huggingface.co/datasets/%s/resolve/main/%s"
                   % (repo, urllib.parse.quote(f)))
        table = pq.read_table(io.BytesIO(raw)).to_pydict()
        acc, qs = _extract(table, task)
        if acc is None:
            continue
        if best is None or len(acc) > len(best[1]):
            best = (f, acc, qs, raw)
    if best is None:
        return None
    f, acc, qs, raw = best
    if keep_raw:
        open(_cache_path("raw", model.replace("/", "__") + "__" + os.path.basename(f)), "wb").write(raw)
    rec = {"model": model, "task": task, "n": len(acc),
           "acc": [int(x > 0.5) for x in acc], "questions": qs,
           "source": {"repo": repo, "file": f}}
    _write_json(key, rec)
    return rec


def matrix(models, task="arc:challenge", align_threshold=0.99, verbose=True):
    """Binary correctness matrix aligned across models.

    Returns (M, kept, dropped). Alignment is positional and VERIFIED against the
    question text; a model that does not line up is dropped loudly, never
    silently pasted in at the wrong offset.
    """
    recs = {}
    for m in models:
        r = fetch(m, task)
        if r is None:
            if verbose:
                print("  %-34s нет данных" % m)
            continue
        recs[m] = r
    if not recs:
        return None, [], list(models)
    ref = max(recs.values(), key=lambda r: r["n"])
    n = ref["n"]
    kept, dropped = [], []
    for m, r in recs.items():
        same = sum(a == b for a, b in zip(ref["questions"], r["questions"])) / n if r["n"] == n else 0.0
        if r["n"] == n and same >= align_threshold:
            kept.append(m)
        else:
            dropped.append((m, "строк %d/%d, совпадение вопросов %.2f" % (r["n"], n, same)))
            if verbose:
                print("  %-34s ИСКЛЮЧЁН (%s)" % (m, dropped[-1][1]))
    M = np.array([recs[m]["acc"] for m in kept], dtype=int).T
    return M, kept, dropped


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Open LLM Leaderboard v1 per-instance correctness")
    ap.add_argument("--list", action="store_true", help="сколько моделей в архиве")
    ap.add_argument("--task", default="arc:challenge")
    ap.add_argument("--models", help="через запятую")
    a = ap.parse_args()
    if a.list:
        ms = list_models()
        print("моделей с результатами в v1: %d" % len(ms))
        print("примеры:", ", ".join(ms[:5]))
    elif a.models:
        M, kept, dropped = matrix(a.models.split(","), a.task)
        print("матрица %s: %s, моделей %d, исключено %d"
              % (a.task, None if M is None else M.shape, len(kept), len(dropped)))
        if M is not None:
            from .stats import mean_pairwise, kish_neff
            k = M.shape[1]
            phi, tet = mean_pairwise(M, "phi"), mean_pairwise(M, "tetrachoric")
            print("  точность %.4f | φ %.4f (n_eff %.2f) | тетрахорика %.4f (n_eff %.2f)"
                  % (M.mean(), phi, kish_neff(k, phi), tet, kish_neff(k, tet)))
