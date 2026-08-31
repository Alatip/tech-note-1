#!/usr/bin/env python3
"""Polygon runner. Every version stays runnable, forever.

    python3 run.py --list                 what versions exist
    python3 run.py v001                   run one, human-readable
    python3 run.py v001 --json            machine-readable
    python3 run.py v001 --tasks 2000      override any DEFAULTS key
    python3 run.py --all                  run every version
    python3 run.py --verify               re-run all, diff against expected.json
    python3 run.py --snapshot v001        record expected.json (do this ON PURPOSE)

Versions are folders under versions/, never config flags: a version is a
different WORLD or a different operator set. Parameter changes are flags.

core/ is shared and NOT frozen per version. A fix in an estimator should move
old numbers — the point of --verify is that the move is visible, attributed to a
core version, and accepted deliberately rather than silently.
"""
import argparse, importlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402

VDIR = os.path.join(HERE, "versions")
TOL = 5e-3


def discover():
    out = {}
    for name in sorted(os.listdir(VDIR)):
        d = os.path.join(VDIR, name)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "run.py")):
            continue
        mod = importlib.import_module("versions.%s.run" % name)
        out[mod.META["id"]] = (name, mod)
    return out


def _flt(o):
    return json.loads(json.dumps(o, default=float))


def cmd_list(vs):
    print("core %s\n" % core.VERSION)
    for vid, (folder, mod) in vs.items():
        m = mod.META
        print("%-6s %-28s %-11s %s" % (vid, m["title"], m["status"], m["date"]))
        print("       объект : %s" % m["object"])
        print("       даёт   : %s" % m["adds"])
        print("       нет    : %s" % ", ".join(m["not_yet"]))
        print("       папка  : versions/%s" % folder)
        print()


def run_version(mod, overrides):
    params = {k: v for k, v in overrides.items() if k in mod.DEFAULTS}
    return _flt(mod.run(**params))


def cmd_verify(vs, snapshot=None):
    bad = 0
    for vid, (folder, mod) in vs.items():
        if snapshot and vid != snapshot:
            continue
        path = os.path.join(VDIR, folder, "expected.json")
        got = mod.key_metrics(run_version(mod, {}))
        if snapshot:
            json.dump({"core_version": core.VERSION, "metrics": got}, open(path, "w"), indent=2)
            print("%s: snapshot written (%d metrics, core %s)" % (vid, len(got), core.VERSION))
            continue
        if not os.path.exists(path):
            print("%s: NO SNAPSHOT — run --snapshot %s" % (vid, vid)); bad += 1; continue
        exp = json.load(open(path))
        drift = [(k, exp["metrics"].get(k), v) for k, v in got.items()
                 if k not in exp["metrics"] or abs(v - exp["metrics"][k]) > TOL]
        if drift:
            bad += 1
            print("%s: DRIFT vs snapshot taken with core %s (now %s)" % (vid, exp["core_version"], core.VERSION))
            for k, e, g in drift:
                print("    %-42s %s -> %s" % (k, "absent" if e is None else "%.5f" % e, "%.5f" % g))
            print("    If the change is intended, re-snapshot and say why in the version's RESULTS.md.")
        else:
            print("%s: ok — %d metrics match (snapshot core %s, now %s)"
                  % (vid, len(got), exp["core_version"], core.VERSION))
    return 1 if bad else 0


def show_v002(r):
    print("--- масштабирование по N, смещений нет")
    print("    %-4s %-14s %-14s %-12s %-12s %s" % ("N", "тики(факт)", "тики(предск)", "работа", "предск", "тики до «все»"))
    for s in r["scaling_no_bias"]:
        print("    %-4d %-14.2f %-14.2f %-12.1f %-12.1f %.1f"
              % (s["n_agents"], s["ticks_to_first_mean"], s["predicted_ticks_to_first"],
                 s["work_to_first_mean"], s["predicted_work"], s["ticks_to_all_mean"]))
    print()
    print("--- свип по смещению, N=%d" % r["params"]["agents"])
    print("    %-8s %-14s %-14s %-14s %s" % ("sigma_b", "достижимых", "нерешаемо", "тики(факт)", "тики(предск)"))
    for s in r["bias_sweep"]:
        print("    %-8.0f %-14.2f %-14.4f %-14.2f %.2f"
              % (s["sigma_b"], s["mean_reachable_agents"], s["unsolvable_fraction"],
                 s["ticks_to_first_mean"], s["predicted_ticks_at_mean_k"]))
    print()
    print("--- одинаковый разброс, знаки смещений общие или разные")
    print("    %-12s %-8s %-14s %-14s %s" % ("режим", "sigma", "достижимых", "нерешаемо", "тики"))
    for s in r["onesided_vs_symmetric"]:
        print("    %-12s %-8.0f %-14.2f %-14.4f %.2f"
              % (s["bias_mode"], s["sigma_b"], s["mean_reachable_agents"],
                 s["unsolvable_fraction"], s["ticks_to_first_mean"]))
    print()
    print("--- мёртвая зона: весь пул сдвинут от нуля (одинаковый знак + порог)")
    print("    %-8s %-14s %-14s %-16s %s" % ("порог", "мин |b| в пуле", "нерешаемо", "предсказано", "тики"))
    for s in r["dead_zone"]:
        print("    %-8.0f %-14d %-14.4f %-16.4f %.2f"
              % (s["bias_floor"], s["min_abs_bias"], s["unsolvable_fraction"],
                 s["predicted_unsolvable"], s["ticks_to_first_mean"]))


def show_v003(r):
    """v003 returns a flat rho/coverage report, not the v001 conditions dict."""
    print("--- пул: %d моделей, %d семейств, %d вопросов" % (r["n_models"], r["n_families"], r["n_items"]))
    if r["dropped"]:
        print("    исключены: %s" % ", ".join(r["dropped"]))
    a = r["accuracy"]
    print("    точность  средняя %.4f | лучшая %.4f | худшая %.4f" % (a["mean"], a["best"], a["worst"]))
    print()
    print("--- rho и эффективная независимость")
    for k in ("phi", "tetra", "phi_same_family", "phi_cross_family",
              "tetra_same_family", "tetra_cross_family"):
        n = r["n_eff"].get(k)
        print("    %-24s %+.4f%s" % (k, r["rho"][k], "   n_eff %.2f" % n if n else ""))
    print()
    print("--- стратификация по сложности (ОТРИЦАТЕЛЬНЫЙ результат, не поправка)")
    for k in ("phi_strat", "tetra_strat", "tetra_strat_cross_family"):
        print("    %-24s %+.4f" % (k, r["rho"][k]))
    print()
    c = r["coverage"]
    print("--- охват")
    print("    хоть одна права %.4f | лучшая одиночная %.4f | прирост %+.1f пп"
          % (c["any_correct"], c["best_single"], c["gain_pp"]))
    print("    ни одна не права: %d из %d (%.1f%%)"
          % (c["none_correct"], r["n_items"], 100.0 * c["none_correct"] / r["n_items"]))


def show_v004(r):
    s = r["spread"]
    p = r["pool"]
    print("--- общий пул: %d моделей на всех 57 предметах (%d семейств); %d моделей на всех задачах"
          % (p["n_common_mmlu"], p["n_families_mmlu"], p["n_common_all"]))
    print()
    print("--- бенчмарки, каждый на своём выжившем пуле")
    print("    %-16s %-8s %-6s %-7s %-7s %-8s %-8s %-7s %s"
          % ("задача", "вопр.", "мод.", "точн.", "phi", "тетра", "±SE", "n_eff", "охват"))
    for b in r["benchmarks"]:
        print("    %-16s %-8d %-6d %-7.3f %-7.3f %-8.3f %-8.3f %-7.2f %.3f"
              % (b["task"], b["n_items"], b["n_models"], b["acc"], b["phi"], b["tetra"],
                 b["tetra_se"], b["n_eff_tetra"], b["coverage"]))
    print()
    print("--- те же задачи на ОДНОМ наборе моделей (честное сравнение размахов)")
    for c in r["common_pool_rows"]:
        print("    %-16s точн. %.3f   тетрахорика %.3f" % (c["task"], c["acc"], c["tetra"]))
    print()
    print("--- 57 предметов MMLU: один формат, один пол угадывания 0.25")
    print("    %-34s %-7s %-7s %-8s %-8s %-7s %s"
          % ("предмет", "вопр.", "точн.", "тетра", "±SE", "n_eff", "охват"))
    for x in sorted(r["subjects"], key=lambda z: z["tetra"]):
        print("    %-34s %-7d %-7.3f %-8.3f %-8.3f %-7.2f %.3f"
              % (x["subject"], x["n_items"], x["acc"], x["tetra"], x["tetra_se"],
                 x["n_eff_tetra"], x["coverage"]))
    print()
    c = r["controls"]
    print("--- контроль: «мало вопросов» или «однородный набор»?  (куски по %d)" % c["chunk_size"])
    print("    MMLU целиком %.3f | случайные куски %.3f (SD %.3f) | предметные куски %.3f"
          % (c["mmlu_pooled_whole"], c["mmlu_random_chunks"]["tetra_mean"],
             c["mmlu_random_chunks"]["tetra_sd"], c["mmlu_subject_mean"]))
    if "arc_whole" in c:
        print("    ARC целиком  %.3f | случайные куски %.3f (SD %.3f)"
              % (c["arc_whole"], c["arc_random_chunks"]["tetra_mean"],
                 c["arc_random_chunks"]["tetra_sd"]))
    print()
    print("--- ГЛАВНОЕ: размах внутри формата против размаха между форматами")
    print("    MMLU (57 предметов)   min %.3f  max %.3f  размах %.3f  медиана %.3f  IQR %.3f"
          % (s["mmlu_tetra_min"], s["mmlu_tetra_max"], s["mmlu_tetra_range"],
             s["mmlu_tetra_median"], s["mmlu_tetra_iqr"]))
    print("    между задачами       min %.3f  max %.3f  размах %.3f"
          % (s["cross_tetra_min"], s["cross_tetra_max"], s["cross_tetra_range"]))
    print("    SD по предметам      сырой %.3f -> с вычтенным шумом %.3f  (шум %.0f%% дисперсии, средний SE %.3f)"
          % (s["mmlu_tetra_sd"], s["mmlu_tetra_sd_denoised"], 100 * s["noise_share"], s["mean_boot_se"]))
    print("    SD между задачами    %.3f" % s["cross_tetra_sd"])
    print("    отношение размахов %.2f | отношение SD (шум вычтен) %.2f"
          % (s["ratio_range"], s["ratio_sd_denoised"]))
    print("    корреляция точность~тетрахорика по 57 точкам: %+.3f" % s["corr_acc_tetra"])
    print("    ниже всех: %s" % ", ".join(s["lowest"]))
    print("    выше всех: %s" % ", ".join(s["highest"]))


def show(vid, mod, r):
    m = mod.META
    print("=" * 74)
    print("%s  %s   [core %s]" % (vid, m["title"], core.VERSION))
    print("объект: %s" % m["object"])
    print("=" * 74)
    print("параметры: %s\n" % ", ".join("%s=%s" % kv for kv in sorted(r["params"].items())))
    if "scaling_no_bias" in r:
        show_v002(r); return
    if "spread" in r:
        show_v004(r); return
    if "conditions" not in r:
        show_v003(r); return
    for cond in ("onesided_control", "twosided"):
        c = r["conditions"][cond]
        R, N, V = c["rho"], c["n_eff"], c["voting"]
        print("--- %s   [%s]" % (cond, c["world"]["criterion"]))
        print("    rho  дисперсионная %.4f | эмпирическая %.4f | phi %.4f | тетрахорика %.4f"
              % (R["variance_decomposition"], R["empirical_continuous"], R["phi_bar"], R["tetrachoric_bar"]))
        print("    n_eff  истина %.2f | phi %.2f | тетрахорика %.2f" % (N["true"], N["phi"], N["tetrachoric"]))
        print("    потолок  пул %.4f | популяция %.4f  (смещение пула %+.3f)"
              % (V["ceiling_detail"]["pool"], V["ceiling_detail"]["population"],
                 V["ceiling_detail"]["pool_mean_bias"]))
        print("             из тетрахорики %.4f | из phi %.4f | из дисперсионной %.4f"
              % (V["ceiling_from_tetrachoric"], V["ceiling_from_phi"], V["ceiling_from_variance_rho"]))
        print()
    print("--- восстановление по свипу")
    print("    %-8s %-10s %-12s %s" % ("var_c", "rho_true", "тетрахорика", "phi"))
    for row in r["sweep_recovery"]:
        print("    %-8.2f %-10.4f %-12.4f %.4f" % (row["var_c"], row["rho_true"],
                                                   row["tetrachoric"], row["phi"]))


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("version", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--snapshot", metavar="VID")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--registry", action="store_true", help="regenerate registry.json from each version's META")
    a, rest = ap.parse_known_args()
    over = {}
    for i in range(0, len(rest) - 1, 2):
        if rest[i].startswith("--"):
            v = rest[i + 1]
            over[rest[i][2:]] = int(v) if v.isdigit() else float(v)

    vs = discover()
    if a.registry:
        import datetime
        reg = {"core_version": core.VERSION,
               "versions": [dict(m.META, folder="versions/" + f) for f, m in vs.values()]}
        json.dump(reg, open(os.path.join(HERE, "registry.json"), "w"), indent=2, ensure_ascii=False)
        print("registry.json: %d версий, core %s" % (len(vs), core.VERSION)); return 0
    if a.list or (not a.version and not a.all and not a.verify and not a.snapshot):
        cmd_list(vs); return 0
    if a.snapshot:
        return cmd_verify(vs, snapshot=a.snapshot)
    if a.verify:
        return cmd_verify(vs)
    targets = list(vs) if a.all else [a.version]
    for vid in targets:
        if vid not in vs:
            print("нет такой версии: %s (есть: %s)" % (vid, ", ".join(vs)), file=sys.stderr); return 2
        folder, mod = vs[vid]
        r = run_version(mod, over)
        if a.json:
            print(json.dumps({"version": vid, "core_version": core.VERSION, "meta": mod.META,
                              "result": r, "key_metrics": mod.key_metrics(r)}, indent=2, ensure_ascii=False))
        else:
            show(vid, mod, r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
