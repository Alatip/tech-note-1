"""v003 — реальный пул LLM: строка «разные лаборатории», посчитанная самими.

Отличие от v001/v002: объект не синтетический. Это те же величины, но на живых
данных Open LLM Leaderboard v1 (см. DATA.md) — и потому здесь появляется
проблема, которой в синтетике нет.

«КОНФАУНД СЛОЖНОСТИ» — ГИПОТЕЗА, КОТОРАЯ ОКАЗАЛАСЬ ЛОЖНОЙ. Она звучала так:
φ по вектору правильности смешивает «оба правы на лёгком» и «оба неправы на
трудном», значит разброс сложности раздувает ρ и его надо убрать
стратификацией по сложности, оценённой на отложенных моделях.

Стратификация реализована ниже и ОСТАВЛЕНА НАМЕРЕННО — но как отрицательный
результат, а не как поправка. На синтетическом мире с известной ρ = 0.500 она
даёт 0.037, то есть уничтожает ровно ту величину, которую должна была очистить.
На реальных данных уходит в минус, что для общей компоненты бессмысленно.

Причина: в однофакторной модели сложность вопроса И ЕСТЬ общая компонента, они
не разделимы по одному наблюдению на пару модель-вопрос. Оценка сложности по
отложенным моделям — это оценка (μ_i + √ρ·c_i), то есть всего общего куска;
обусловливание на неё убирает искомое по построению. Отрицательные значения —
классическое смещение коллайдера: если известно среднее по 22 моделям, а модель
A справилась лучше, то B обязана хуже.

ВЕРНЫЙ ОЦЕНЩИК — НЕСТРАТИФИЦИРОВАННАЯ ТЕТРАХОРИКА. На полигоне она даёт 0.5115
при истинных 0.500. Разделить μ_i и c_i можно только моделью с повторными
наблюдениями на пару (несколько сэмплов на модель) или IRT-подгонкой, где
сложность и дискриминация оцениваются совместно, а не подставляются точечно.
"""
import itertools
import numpy as np

from core.hfdata import matrix
from core.stats import phi_coefficient, tetrachoric, kish_neff

META = {
    "id": "v003",
    "title": "Реальный пул LLM: разные лаборатории",
    "date": "2026-08-30",
    "status": "первый прогон",
    "object": "матрица правильности на вопрос из архива Open LLM Leaderboard v1; модели разных семейств и калибров",
    "adds": "своя, защищаемая строка «разные лаборатории»: попарная тетрахорика с настоящими маргиналями + контроль конфаунда сложности",
    "operators": ["агрегация", "охват"],
    "not_yet": ["разные линзы (требует инференса)", "ρ_v (требует инференса)"],
    "evidence_level": "measured_llm",
}

DEFAULTS = {"task": "arc:challenge", "deciles": 10}

POOL = [
 ("meta-llama","meta-llama/Llama-2-7b-hf"),("meta-llama","meta-llama/Llama-2-13b-hf"),
 ("meta-llama","meta-llama/Llama-2-70b-hf"),("meta-llama","meta-llama/Meta-Llama-3-8B"),
 ("mistral","mistralai/Mistral-7B-v0.1"),("mistral","mistralai/Mixtral-8x7B-v0.1"),
 ("qwen","Qwen/Qwen-7B"),("qwen","Qwen/Qwen-14B"),("qwen","Qwen/Qwen1.5-7B"),("qwen","Qwen/Qwen1.5-72B"),
 ("falcon","tiiuae/falcon-7b"),("falcon","tiiuae/falcon-40b"),
 ("eleuther","EleutherAI/gpt-j-6b"),("eleuther","EleutherAI/gpt-neox-20b"),
 ("google","google/gemma-7b"),("google","google/gemma-2b"),
 ("microsoft","microsoft/phi-2"),("microsoft","microsoft/phi-1_5"),
 ("01-ai","01-ai/Yi-6B"),("01-ai","01-ai/Yi-34B"),
 ("mosaic","mosaicml/mpt-7b"),("mosaic","mosaicml/mpt-30b"),
 ("bigscience","bigscience/bloom-7b1"),("stability","stabilityai/stablelm-base-alpha-7b"),
 ("upstage","upstage/SOLAR-10.7B-v1.0"),("deci","Deci/DeciLM-7B"),
 ("tigerbot","TigerResearch/tigerbot-13b-base"),("openllama","openlm-research/open_llama_7b"),
]


def _pair_stats(a, b, difficulty, deciles):
    """Unstratified and difficulty-stratified phi/tetrachoric for one pair."""
    out = {"phi": phi_coefficient(a, b), "tetra": tetrachoric(a, b),
           "p1": float(a.mean()), "p2": float(b.mean())}
    edges = np.quantile(difficulty, np.linspace(0, 1, deciles + 1))
    edges[-1] += 1e-9
    ph, te, w = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (difficulty >= lo) & (difficulty < hi)
        if m.sum() < 40:
            continue
        x, y = a[m], b[m]
        if x.std() == 0 or y.std() == 0:
            continue
        p = phi_coefficient(x, y)
        t = tetrachoric(x, y)
        if np.isnan(p) or np.isnan(t):
            continue
        ph.append(p); te.append(t); w.append(m.sum())
    if w:
        w = np.array(w, dtype=float); w /= w.sum()
        out["phi_strat"] = float(np.sum(w * np.array(ph)))
        out["tetra_strat"] = float(np.sum(w * np.array(te)))
        out["strata_used"] = len(w)
    else:
        out["phi_strat"] = out["tetra_strat"] = float("nan"); out["strata_used"] = 0
    return out


def run(**kw):
    p = dict(DEFAULTS); p.update(kw)
    names = [m for _, m in POOL]
    fam = {m: f for f, m in POOL}
    M, kept, dropped = matrix(names, task=p["task"], verbose=False)
    k = M.shape[1]
    fams = [fam[m] for m in kept]

    pairs = []
    for i, j in itertools.combinations(range(k), 2):
        # difficulty from the OTHER models only — no circularity
        others = [c for c in range(k) if c not in (i, j)]
        diff = M[:, others].mean(1)
        s = _pair_stats(M[:, i], M[:, j], diff, p["deciles"])
        s["a"], s["b"] = kept[i], kept[j]
        s["same_family"] = fams[i] == fams[j]
        pairs.append(s)

    def agg(key, subset=None):
        v = [x[key] for x in pairs if (subset is None or subset(x)) and not np.isnan(x[key])]
        return float(np.mean(v)) if v else float("nan")

    none = (1 - M).all(1)
    res = {
        "params": p, "n_items": int(M.shape[0]), "n_models": k,
        "n_families": len(set(fams)), "dropped": [d[0] for d in dropped],
        "accuracy": {"mean": float(M.mean()), "best": float(M.mean(0).max()),
                     "worst": float(M.mean(0).min()),
                     "per_model": {m: float(M[:, i].mean()) for i, m in enumerate(kept)}},
        "rho": {
            "phi": agg("phi"), "tetra": agg("tetra"),
            "phi_strat": agg("phi_strat"), "tetra_strat": agg("tetra_strat"),
            "phi_same_family": agg("phi", lambda x: x["same_family"]),
            "phi_cross_family": agg("phi", lambda x: not x["same_family"]),
            "tetra_same_family": agg("tetra", lambda x: x["same_family"]),
            "tetra_cross_family": agg("tetra", lambda x: not x["same_family"]),
            "tetra_strat_cross_family": agg("tetra_strat", lambda x: not x["same_family"]),
        },
        "coverage": {"any_correct": float(1 - none.mean()), "best_single": float(M.mean(0).max()),
                     "none_correct": int(none.sum()),
                     "gain_pp": float(100 * ((1 - none.mean()) - M.mean(0).max()))},
        "models": kept,
    }
    for key in ("phi", "tetra", "phi_strat", "tetra_strat", "tetra_strat_cross_family"):
        r = res["rho"][key]
        res.setdefault("n_eff", {})[key] = kish_neff(k, r) if not np.isnan(r) else float("nan")
    return res


def key_metrics(r):
    m = {"n_models": r["n_models"], "n_items": r["n_items"], "acc_mean": r["accuracy"]["mean"],
         "coverage": r["coverage"]["any_correct"]}
    for k2, v in r["rho"].items():
        m["rho." + k2] = v
    for k2, v in r["n_eff"].items():
        m["neff." + k2] = v
    return m
