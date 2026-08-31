"""Massovaya dokachka: fill .cache/ for many model-task pairs at once.

WHY THIS EXISTS. `hfdata.fetch` downloads one model-task pair. v004 needs 1736
of them (28 models x 57 MMLU subjects, plus six whole benchmarks), and doing
that one at a time from a version's run() would mean a version that cannot be
re-run without the network. So filling the cache is a SEPARATE, idempotent step:
run it once, then every version reads cache only.

    python3 -m core.prefetch --mmlu                 all 57 subjects, default pool
    python3 -m core.prefetch --tasks arc:challenge,gsm8k
    python3 -m core.prefetch --mmlu --tasks hellaswag --workers 8

Idempotent: a pair already in .cache/ is skipped, so re-running after a network
failure costs only the missing pairs. Failures are printed, never swallowed —
a silently missing model would shrink the common pool and move every number.

TWO TRAPS, BOTH PAID FOR (see DATA.md):
  * cache writes must stay atomic — running this alongside `run.py --verify`
    once crashed the verify on a half-written JSON file;
  * pyarrow sometimes deadlocks in ThreadPool teardown AFTER all work is done.
    If the final line printed and the process is still alive, it is stuck in
    exit(), not working: kill it, the cache is complete.
"""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .hfdata import fetch, _cache_path

MMLU_SUBJECTS = [
 'abstract_algebra', 'anatomy', 'astronomy', 'business_ethics', 'clinical_knowledge',
 'college_biology', 'college_chemistry', 'college_computer_science', 'college_mathematics',
 'college_medicine', 'college_physics', 'computer_security', 'conceptual_physics',
 'econometrics', 'electrical_engineering', 'elementary_mathematics', 'formal_logic',
 'global_facts', 'high_school_biology', 'high_school_chemistry',
 'high_school_computer_science', 'high_school_european_history', 'high_school_geography',
 'high_school_government_and_politics', 'high_school_macroeconomics',
 'high_school_mathematics', 'high_school_microeconomics', 'high_school_physics',
 'high_school_psychology', 'high_school_statistics', 'high_school_us_history',
 'high_school_world_history', 'human_aging', 'human_sexuality', 'international_law',
 'jurisprudence', 'logical_fallacies', 'machine_learning', 'management', 'marketing',
 'medical_genetics', 'miscellaneous', 'moral_disputes', 'moral_scenarios', 'nutrition',
 'philosophy', 'prehistory', 'professional_accounting', 'professional_law',
 'professional_medicine', 'professional_psychology', 'public_relations',
 'security_studies', 'sociology', 'us_foreign_policy', 'virology', 'world_religions']


def cached(model, task):
    return os.path.exists(_cache_path("bits", task.replace(":", "_"),
                                      model.replace("/", "__") + ".json"))


def prefetch(models, tasks, workers=8, verbose=True):
    """-> (n_ok, failures). Skips what is already cached."""
    todo = [(m, t) for t in tasks for m in models if not cached(m, t)]
    if verbose:
        print("пар всего %d, качать %d" % (len(models) * len(tasks), len(todo)), flush=True)
    lock, done, failures = threading.Lock(), [0], []
    t0 = time.time()

    def job(mt):
        m, t = mt
        try:
            r = fetch(m, t)
            st = "нет данных" if r is None else "n=%d" % r["n"]
            if r is None:
                failures.append((m, t, "нет данных"))
        except Exception as e:
            st = "ОШИБКА %s" % type(e).__name__
            failures.append((m, t, st))
        with lock:
            done[0] += 1
            if verbose and (done[0] % 25 == 0 or not st.startswith("n=")):
                print("[%5d/%5d %6.0fs] %-42s %-34s %s"
                      % (done[0], len(todo), time.time() - t0, t, m, st), flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(job, todo))
    if verbose:
        print("готово за %.0fs, неудач %d" % (time.time() - t0, len(failures)), flush=True)
        for m, t, why in failures:
            print("  НЕ ВЗЯЛОСЬ %-34s %-42s %s" % (m, t, why), flush=True)
    return len(todo) - len(failures), failures


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", help="через запятую, например arc:challenge,gsm8k")
    ap.add_argument("--mmlu", action="store_true", help="все 57 предметов hendrycksTest-*")
    ap.add_argument("--models", help="через запятую; по умолчанию пул v003")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    if a.models:
        models = [m.strip() for m in a.models.split(",") if m.strip()]
    else:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from versions.v003_real_llm_pool.run import POOL
        models = [m for _, m in POOL]

    tasks = [t.strip() for t in (a.tasks or "").split(",") if t.strip()]
    if a.mmlu:
        tasks += ["hendrycksTest-" + s for s in MMLU_SUBJECTS]
    if not tasks:
        ap.error("нечего качать: задайте --tasks и/или --mmlu")

    _, failures = prefetch(models, tasks, workers=a.workers)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
