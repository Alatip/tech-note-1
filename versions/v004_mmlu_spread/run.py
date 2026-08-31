"""v004 — разброс ρ ВНУТРИ одного формата: 57 предметов MMLU.

ЗАЧЕМ. v003 померил ρ на трёх бенчмарках одним пулом и получил порядок
arc (0.865) > winogrande (0.614) > gsm8k (0.350). Напрашивалось объяснение
«формат»: множественный выбор даёт общие дистракторы, которые притягивают
ошибки всех моделей одинаково; генеративная задача общих притягателей не имеет.

Объяснение было НЕПРОВЕРЕННЫМ. Три бенчмарка различаются одновременно форматом,
полом угадывания (0.25 / 0.5 / 0), предметной областью и средней точностью — по
трём точкам с четырьмя различиями не разделить ничего.

MMLU даёт нужный контроль: 57 предметов, У ВСЕХ один формат (выбор из 4) и один
пол угадывания (0.25). Всё, что остаётся между предметами — содержание. Значит:

    размах ρ по 57 предметам ~ размаху по бенчмаркам  ->  формат ни при чём
    размах ρ по 57 предметам << размаха по бенчмаркам ->  формат подтверждён

ЧТО ЗДЕСЬ ЛЕГКО СЛОМАТЬ И ПОЧЕМУ ЭТОГО НЕ СДЕЛАНО:

1. РАЗНЫЕ ПУЛЫ НА РАЗНЫХ ПРЕДМЕТАХ. matrix() выбрасывает не выровнявшиеся
   модели, и на каждом предмете набор выживших свой. Тогда разброс ρ между
   предметами частично оказался бы разбросом СОСТАВА ПУЛА, а не задач. Поэтому
   все 57 предметов считаются на ОДНОМ пересечении моделей (COMMON POOL), и
   то же сделано для кросс-бенчмарочного сравнения.

2. ШУМ ОЦЕНИВАНИЯ. У предмета MMLU от 100 до 1534 вопросов; тетрахорика на 100
   вопросах шумит. Наблюдаемая дисперсия по предметам = истинная + шум. Поэтому
   на каждый предмет считается бутстрап-CI и размах докладывается ДВАЖДЫ:
   сырой и с вычтенным шумом (Var_true = Var_obs - mean(SE^2)).

3. φ НЕПРИГОДЕН ДЛЯ ЭТОГО ВОПРОСА. Он занижает латентную ρ тем сильнее, чем
   дальше маргиналь от 0.5, а точности предметов идут от пола угадывания до
   ~0.8. Разброс φ по предметам смешан с разбросом точности. Считается как
   контроль, выводы по нему не делаются.

4. Стратификация по сложности не применяется — v003 показал, что она
   уничтожает измеряемую величину (на синтетике с ρ=0.500 даёт 0.037).

ЧЕГО ЭТА ВЕРСИЯ НЕ ДЕЛАЕТ. Пол угадывания 0.25 нарушает пробит-допущение у ВСЕХ
57 предметов ОДИНАКОВО. Это делает законным сравнение предметов между собой и
НЕ делает законным абсолютное значение: тетрахорика здесь — оценка сверху с
общим смещением. Разделяется 3PL-моделью IRT, не сделано.
"""
import numpy as np

from core.hfdata import matrix
from core.stats import (mean_pairwise, mean_tetrachoric, kish_neff, pair_margins,
                        tetrachoric_vec)
from versions.v003_real_llm_pool.run import POOL

META = {
    "id": "v004",
    "title": "Разброс ρ внутри формата: 57 предметов MMLU",
    "date": "2026-08-31",
    "status": "первый прогон",
    "object": "тот же пул моделей на 57 предметах MMLU (один формат, один пол угадывания) плюс пять бенчмарков разного формата",
    "adds": "прямая проверка объяснения «формат»: размах ρ внутри одного формата против размаха между форматами, с поправкой на шум оценивания и на общий пул",
    "operators": ["агрегация", "охват"],
    "not_yet": ["контроль на угадывание (3PL IRT)", "ρ_v (требует инференса)"],
    "evidence_level": "measured_llm",
}

DEFAULTS = {"n_boot": 100, "seed": 0, "min_items": 60}

SUBJECTS = [
 'abstract_algebra','anatomy','astronomy','business_ethics','clinical_knowledge',
 'college_biology','college_chemistry','college_computer_science','college_mathematics',
 'college_medicine','college_physics','computer_security','conceptual_physics','econometrics',
 'electrical_engineering','elementary_mathematics','formal_logic','global_facts',
 'high_school_biology','high_school_chemistry','high_school_computer_science',
 'high_school_european_history','high_school_geography','high_school_government_and_politics',
 'high_school_macroeconomics','high_school_mathematics','high_school_microeconomics',
 'high_school_physics','high_school_psychology','high_school_statistics','high_school_us_history',
 'high_school_world_history','human_aging','human_sexuality','international_law','jurisprudence',
 'logical_fallacies','machine_learning','management','marketing','medical_genetics',
 'miscellaneous','moral_disputes','moral_scenarios','nutrition','philosophy','prehistory',
 'professional_accounting','professional_law','professional_medicine','professional_psychology',
 'public_relations','security_studies','sociology','us_foreign_policy','virology','world_religions']

# Подпись каждого бенчмарка — не «формат» в смысле «выбор или генерация», а ЧТО
# ИМЕННО СРАВНИВАЕТСЯ ПРИ ОЦЕНКЕ. Различие вскрылось уже после прогона и
# проверено глазами на самих данных (колонка `choices` в parquet, Mistral-7B):
#   arc          ['The air stays cleaner.', 'Cars can travel at faster speeds.', ...]
#   hellaswag    четыре длинных продолжения текста
#   mmlu         ['A', 'B', 'C', 'D']            <-- БУКВЫ, без содержания
# То есть MMLU и ARC — оба «выбор из 4 с полом 0.25», но сравниваются у них
# РАЗНЫЕ вещи. Воспроизвести проверку: см. README, раздел «Что сравнивается».
BENCHMARKS = [
    ("arc:challenge", "4 варианта, сравниваются ТЕКСТЫ ответов, пол 0.25"),
    ("hellaswag", "4 варианта, сравниваются длинные ТЕКСТЫ-продолжения, пол 0.25"),
    ("truthfulqa:mc", "варианты-ТЕКСТЫ, дистракторы подобраны правдоподобными (mc1)"),
    ("winogrande", "2 варианта-ТЕКСТА, различаются одним словом, пол 0.5"),
    ("gsm8k", "генерация, вариантов нет, пола нет"),
]


def _stats(M):
    """Everything reported for one correctness matrix (n_items x k_models)."""
    n, k = M.shape
    acc = M.mean(0)
    best = int(np.argmax(acc))
    any_ok = M.any(1)
    none_ok = ~any_ok
    all_ok = M.all(1)
    phi = mean_pairwise(M, "phi")
    tet = mean_tetrachoric(M)
    return {
        "n_items": int(n), "n_models": int(k),
        "acc": float(M.mean()), "acc_best": float(acc.max()), "acc_worst": float(acc.min()),
        "phi": phi, "tetra": tet,
        "n_eff_phi": kish_neff(k, phi), "n_eff_tetra": kish_neff(k, tet),
        "coverage": float(any_ok.mean()),
        "wall_pct": float(100 * none_ok.mean()),
        "all_clear_pct": float(100 * all_ok.mean()),
        # «Прирост охвата над лучшей одиночной» и «доля вопросов, где пул взял,
        # а лучшая одиночная не смогла» — это ОДНО И ТО ЖЕ ЧИСЛО, а не два.
        # Тождество: P(есть верный & лучшая ошиблась)
        #          = P(есть верный) - P(есть верный & лучшая права)
        #          = P(есть верный) - P(лучшая права),
        # потому что «лучшая права» влечёт «есть верный». Проверено численно
        # (совпадают до последнего знака), так что докладывается одно число.
        "pool_beats_pct": float(100 * (any_ok.mean() - acc.max())),
        "best_model": best,
    }


def _boot_tetra(M, n_boot, seed):
    """Item-level bootstrap SE of the mean pairwise tetrachoric."""
    if n_boot <= 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = tetrachoric_vec(*pair_margins(M[idx]))
        v = v[~np.isnan(v)]
        if len(v):
            vals.append(float(np.mean(v)))
    if len(vals) < 3:
        return float("nan"), float("nan"), float("nan")
    a = np.array(vals)
    return float(a.std(ddof=1)), float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))


def _chunk_control(M, size, seed, max_chunks=57):
    """Mean tetrachoric over RANDOM disjoint chunks of `size` items.

    This is the control that keeps the version honest. A subject of MMLU differs
    from a whole benchmark in two ways at once: it has few items, and its items
    are homogeneous in content. Random chunks of the same size separate them —
    random sampling preserves the spread of item difficulty, so if small n alone
    were the cause, random chunks would drop just as far as subjects do.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(M.shape[0])
    n_chunks = min(max_chunks, M.shape[0] // size)
    vals = [mean_tetrachoric(M[idx[i * size:(i + 1) * size]]) for i in range(n_chunks)]
    vals = [v for v in vals if not np.isnan(v)]
    return {"size": int(size), "n_chunks": len(vals),
            "tetra_mean": float(np.mean(vals)), "tetra_sd": float(np.std(vals, ddof=1)),
            "tetra_median": float(np.median(vals))}


def _restrict(M, kept, common):
    """Same models, same order, on every task — otherwise the spread across
    subjects would partly be a spread of pool composition."""
    idx = [kept.index(m) for m in common]
    return M[:, idx]


def _load(task, names):
    M, kept, dropped = matrix(names, task=task, verbose=False)
    if M is None:
        return None, [], [d[0] if isinstance(d, tuple) else d for d in dropped]
    return M, kept, [d[0] if isinstance(d, tuple) else d for d in dropped]


def run(**kw):
    p = dict(DEFAULTS); p.update(kw)
    names = [m for _, m in POOL]
    fam = {m: f for f, m in POOL}

    # ---- load everything once -------------------------------------------
    loaded = {}
    for task, _fmt in BENCHMARKS:
        M, kept, _ = _load(task, names)
        if M is not None:
            loaded[task] = (M, kept)
    subj_loaded = {}
    for s in SUBJECTS:
        M, kept, _ = _load("hendrycksTest-" + s, names)
        if M is not None and M.shape[0] >= p["min_items"]:
            subj_loaded[s] = (M, kept)

    # ---- common pools ----------------------------------------------------
    subj_common = sorted(set.intersection(*[set(k) for _, k in subj_loaded.values()]))
    all_common = sorted(set(subj_common).intersection(
        *[set(k) for _, k in loaded.values()])) if loaded else subj_common

    # pooled MMLU: all 57 subjects concatenated, one model set
    pooled = np.vstack([_restrict(M, kept, subj_common) for M, kept in
                        (subj_loaded[s] for s in sorted(subj_loaded))])

    # ---- per subject, on the COMMON pool ---------------------------------
    subjects = []
    for i, s in enumerate(sorted(subj_loaded)):
        M, kept = subj_loaded[s]
        Mc = _restrict(M, kept, subj_common)
        st = _stats(Mc)
        se, lo, hi = _boot_tetra(Mc, p["n_boot"], p["seed"] + 1000 + i)
        st.update(subject=s, tetra_se=se, tetra_lo=lo, tetra_hi=hi)
        subjects.append(st)

    # ---- per benchmark, on its own kept pool (comparable to v003) ---------
    benchmarks = []
    for i, (task, fmt) in enumerate(BENCHMARKS):
        if task not in loaded:
            continue
        M, kept = loaded[task]
        st = _stats(M)
        se, lo, hi = _boot_tetra(M, p["n_boot"], p["seed"] + i)
        st.update(task=task, format=fmt, tetra_se=se, tetra_lo=lo, tetra_hi=hi,
                  n_families=len(set(fam[m] for m in kept)))
        benchmarks.append(st)
    st = _stats(pooled)
    se, lo, hi = _boot_tetra(pooled, max(20, p["n_boot"] // 4), p["seed"] + 99)
    st.update(task="mmlu (все 57)", format="4 варианта, сравниваются БУКВЫ A/B/C/D, пол 0.25",
              tetra_se=se, tetra_lo=lo, tetra_hi=hi,
              n_families=len(set(fam[m] for m in subj_common)))
    benchmarks.append(st)

    # ---- the same benchmarks on ONE model set, so the two spreads are
    #      measured on identical pools and the comparison is not confounded
    common_rows = []
    for task, _fmt in BENCHMARKS:
        if task not in loaded:
            continue
        M, kept = loaded[task]
        if not set(all_common).issubset(kept):
            continue
        common_rows.append({"task": task, "tetra": mean_tetrachoric(_restrict(M, kept, all_common)),
                            "acc": float(_restrict(M, kept, all_common).mean())})
    Mp = _restrict(pooled, subj_common, all_common)
    common_rows.append({"task": "mmlu (все 57)", "tetra": mean_tetrachoric(Mp),
                        "acc": float(Mp.mean())})

    # ---- range-restriction control ---------------------------------------
    med_size = int(np.median([x["n_items"] for x in subjects]))
    controls = {
        "chunk_size": med_size,
        "mmlu_pooled_whole": mean_tetrachoric(pooled),
        "mmlu_random_chunks": _chunk_control(pooled, med_size, p["seed"] + 7),
        "mmlu_subject_mean": float(np.mean([x["tetra"] for x in subjects])),
    }
    if "arc:challenge" in loaded:
        Ma = loaded["arc:challenge"][0]
        controls["arc_whole"] = mean_tetrachoric(Ma)
        controls["arc_random_chunks"] = _chunk_control(Ma, med_size, p["seed"] + 8)

    # ---- spread: the whole point of the version --------------------------
    tv = np.array([s["tetra"] for s in subjects])
    se = np.array([s["tetra_se"] for s in subjects])
    var_obs = float(tv.var(ddof=1))
    noise = float(np.nanmean(se ** 2))
    var_true = max(0.0, var_obs - noise)
    q1, q3 = np.quantile(tv, [0.25, 0.75])
    bench_t = np.array([r["tetra"] for r in common_rows])
    order = np.argsort(tv)
    acc_v = np.array([s["acc"] for s in subjects])
    spread = {
        "n_subjects": len(subjects),
        "mmlu_tetra_min": float(tv.min()), "mmlu_tetra_max": float(tv.max()),
        "mmlu_tetra_range": float(tv.max() - tv.min()),
        "mmlu_tetra_median": float(np.median(tv)),
        "mmlu_tetra_iqr": float(q3 - q1), "mmlu_tetra_q1": float(q1), "mmlu_tetra_q3": float(q3),
        "mmlu_tetra_sd": float(np.sqrt(var_obs)),
        "mmlu_tetra_sd_denoised": float(np.sqrt(var_true)),
        "noise_share": float(noise / var_obs) if var_obs > 0 else float("nan"),
        "mean_boot_se": float(np.nanmean(se)),
        "cross_tetra_min": float(bench_t.min()), "cross_tetra_max": float(bench_t.max()),
        "cross_tetra_range": float(bench_t.max() - bench_t.min()),
        "cross_tetra_sd": float(bench_t.std(ddof=1)),
        "ratio_range": float((tv.max() - tv.min()) / (bench_t.max() - bench_t.min())),
        "ratio_sd_denoised": float(np.sqrt(var_true) / bench_t.std(ddof=1)),
        "corr_acc_tetra": float(np.corrcoef(acc_v, tv)[0, 1]),
        "lowest": [subjects[i]["subject"] for i in order[:5]],
        "highest": [subjects[i]["subject"] for i in order[-5:][::-1]],
    }

    return {
        "params": p,
        "pool": {"common_mmlu": subj_common, "n_common_mmlu": len(subj_common),
                 "common_all": all_common, "n_common_all": len(all_common),
                 "n_families_mmlu": len(set(fam[m] for m in subj_common))},
        "benchmarks": benchmarks,
        "common_pool_rows": common_rows,
        "subjects": subjects,
        "controls": controls,
        "spread": spread,
    }


def key_metrics(r):
    s = r["spread"]
    m = {"n_subjects": s["n_subjects"], "n_common_mmlu": r["pool"]["n_common_mmlu"],
         "n_common_all": r["pool"]["n_common_all"]}
    for k in ("mmlu_tetra_min", "mmlu_tetra_max", "mmlu_tetra_median", "mmlu_tetra_iqr",
              "mmlu_tetra_sd", "mmlu_tetra_sd_denoised", "cross_tetra_range",
              "cross_tetra_sd", "ratio_range", "ratio_sd_denoised", "corr_acc_tetra"):
        m["spread." + k] = s[k]
    c = r["controls"]
    m["ctl.mmlu_pooled"] = c["mmlu_pooled_whole"]
    m["ctl.mmlu_random_chunks"] = c["mmlu_random_chunks"]["tetra_mean"]
    m["ctl.mmlu_subject_mean"] = c["mmlu_subject_mean"]
    if "arc_whole" in c:
        m["ctl.arc_whole"] = c["arc_whole"]
        m["ctl.arc_random_chunks"] = c["arc_random_chunks"]["tetra_mean"]
    for b in r["benchmarks"]:
        m["bench.%s.tetra" % b["task"]] = b["tetra"]
        m["bench.%s.acc" % b["task"]] = b["acc"]
    return m
