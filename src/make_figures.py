"""Figures for RESULTS.md.  All labels in English.  Every figure is generated
straight from the results JSONs -- nothing is typed in by hand."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
R = C.RESULTS_DIR
F = C.FIG_DIR


def load(n):
    p = os.path.join(R, n)
    return json.load(open(p)) if os.path.exists(p) else None


SHORT = {
    "BM25": "BM25",
    "Dense-zeroshot-MiniLM": "MiniLM (zero-shot)",
    "Dense-zeroshot-BGEsmall": "BGE-small (zero-shot)",
    "dssm_infonce_s20250804": "DSSM InfoNCE (seed 1)",
    "dssm_infonce_s20250805": "DSSM InfoNCE (seed 2)",
    "dssm_infonce_s20250806": "DSSM InfoNCE (seed 3)",
    "dssm_orig_pairwise": "DSSM original recipe\n(pairwise BCE, pooler-only)",
    "dssm_bertbase_infonce": "DSSM BERT-base\n(pooler output)",
}


def fig_stage2(s2):
    if not s2:
        return
    for qs in s2["arms"]:
        arms = s2["arms"][qs]
        names = [n for n in arms]
        order = sorted(names, key=lambda n: -arms[n]["ndcg@10"]["mean"])
        fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(order) + 1.6))
        y = np.arange(len(order))
        for off, key, col in [(-0.22, "recall@5", "#3b6ea5"), (0.0, "ndcg@10", "#c26b3f"),
                              (0.22, "mrr@10", "#5f8f5f")]:
            v = [arms[n][key]["mean"] for n in order]
            e = [arms[n][key]["std"] for n in order]
            ax.barh(y + off, v, height=0.2, xerr=e, label=key, color=col,
                    error_kw={"lw": 0.7, "capsize": 2})
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT.get(n, n).replace("Hybrid-weighted", "Hybrid weighted")
                            for n in order], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("score (error bars = 1000-sample bootstrap SE over queries)")
        ax.set_title(f"Stage 2 - first-stage retrieval ablation, {qs} query set "
                     f"(n={arms[order[0]]['_n']}, 5,659-chunk index)", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(F, f"stage2_retrieval_{qs}.png"))
        plt.close(fig)


def fig_rerank(s2, s3):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, qs in zip(axes, ["synthetic", "handwritten"]):
        for res, tag, col in [(s2, "CE layer-11 only (original recipe)", "#b4453c"),
                              (s3, "CE full unfreeze", "#3b6ea5")]:
            if not res or "rerank" not in res or qs not in res["rerank"]:
                continue
            ks, v, e = [], [], []
            for k in C.RERANK_K_GRID:
                keys = [kk for kk in res["rerank"][qs] if kk.endswith(f"|K={k}")]
                if not keys:
                    continue
                vals = [res["rerank"][qs][kk]["ndcg@10"]["mean"] for kk in keys]
                ks.append(k)
                v.append(np.mean(vals))
                e.append(np.std(vals, ddof=1) if len(vals) > 1
                         else res["rerank"][qs][keys[0]]["ndcg@10"]["std"])
            if ks:
                ax.errorbar(ks, v, yerr=e, marker="o", ms=4, lw=1.4, capsize=3,
                            label=tag, color=col)
        base = res.get("rerank_base_arm") if res else None
        if s2 and base and qs in s2["arms"] and base in s2["arms"][qs]:
            b = s2["arms"][qs][base]["ndcg@10"]["mean"]
            ax.axhline(b, ls="--", lw=1.2, color="#444",
                       label="first stage, no rerank")
        ax.set_xscale("log")
        ax.set_xticks(C.RERANK_K_GRID)
        ax.set_xticklabels([str(k) for k in C.RERANK_K_GRID])
        ax.set_xlabel("rerank depth K (candidates re-scored)")
        ax.set_ylabel("NDCG@10")
        ax.set_title(f"{qs} query set", fontsize=9)
        ax.legend(fontsize=6.5)
    fig.suptitle("Stage 3 - does cross-encoder reranking pay for itself?", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "stage3_rerank_gain_curve.png"))
    plt.close(fig)


def fig_latency(s2, s3):
    lat = (s3 or {}).get("stage3_first_stage_latency_ms") or \
          (s2 or {}).get("stage3_first_stage_latency_ms") or {}
    rer = {}
    src = s3 if (s3 and "rerank" in s3) else s2
    if src and "rerank" in src and "synthetic" in src["rerank"]:
        for kk, vv in src["rerank"]["synthetic"].items():
            if "rerank_latency_ms" in vv:
                K = int(kk.split("K=")[1])
                rer.setdefault(K, []).append(vv["rerank_latency_ms"])
    if not lat and not rer:
        return
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels, p50, p95 = [], [], []
    for n, v in lat.items():
        labels.append(f"first stage:\n{n[:26]}")
        p50.append(v["p50"]); p95.append(v["p95"])
    for K in sorted(rer):
        labels.append(f"rerank\nK={K}")
        p50.append(np.mean([x["p50"] for x in rer[K]]))
        p95.append(np.mean([x["p95"] for x in rer[K]]))
    x = np.arange(len(labels))
    ax.bar(x - 0.19, p50, 0.38, label="P50", color="#3b6ea5")
    ax.bar(x + 0.19, p95, 0.38, label="P95", color="#c26b3f")
    for i, (a, b) in enumerate(zip(p50, p95)):
        ax.text(i - 0.19, a, f"{a:.0f}", ha="center", va="bottom", fontsize=6)
        ax.text(i + 0.19, b, f"{b:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("latency per query (ms)")
    ax.set_title("Stage 3 - per-stage latency, single query, RTX 5090", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "stage3_latency_breakdown.png"))
    plt.close(fig)


def fig_stage56(s5, s6):
    if not s5 or not s6:
        return
    arms = [a for a in ["A", "B", "C", "D"] if a in s5["arms"]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    x = np.arange(len(arms))
    for ax, key, src, ttl in [
            (axes[0], "schema_valid_rate", s5, "Schema validity rate"),
            (axes[1], "field_completeness", s5, "Field completeness"),
            (axes[2], "overall_violation_rate_plan", s6,
             "Domain-constraint violation rate\n(plans with >=1 violation)")]:
        v = [src["arms"][a][key]["mean"] for a in arms]
        e = [src["arms"][a][key]["std"] for a in arms]
        col = ["#8a8a8a", "#3b6ea5", "#5f8f5f", "#c26b3f"][:len(arms)]
        ax.bar(x, v, 0.6, yerr=e, color=col, capsize=3, error_kw={"lw": 0.8})
        for i, (a, b) in enumerate(zip(v, e)):
            ax.text(i, a + b + 0.02, f"{a:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(arms)
        ax.set_ylim(0, 1.15)
        ax.set_title(ttl, fontsize=8.5)
        ax.set_xlabel("arm")
    fig.suptitle("Stage 5/6 - A bare prompt | B +schema | C +schema repair | "
                 "D +domain validator repair   (error bars = SD over 3 seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "stage56_structured_output.png"))
    plt.close(fig)

    ba = s6.get("arm_D_before_vs_after_domain_loop", {}).get("by_rule", {})
    rules = [r for r in ba if ba[r]["before"] and ba[r]["after"]]
    if rules:
        fig, ax = plt.subplots(figsize=(8.4, 3.6))
        x = np.arange(len(rules))
        b = [ba[r]["before"]["mean"] for r in rules]
        af = [ba[r]["after"]["mean"] for r in rules]
        eb = [ba[r]["before"]["std"] for r in rules]
        ea = [ba[r]["after"]["std"] for r in rules]
        ax.bar(x - 0.2, b, 0.4, yerr=eb, label="before validator feedback (= what arm C ships)",
               color="#b4453c", capsize=3, error_kw={"lw": 0.8})
        ax.bar(x + 0.2, af, 0.4, yerr=ea, label="after <=2 validator-driven rounds",
               color="#3b7a57", capsize=3, error_kw={"lw": 0.8})
        for i, (u, w) in enumerate(zip(b, af)):
            ax.text(i - 0.2, u + 0.02, f"{u*100:.0f}%", ha="center", fontsize=6.5)
            ax.text(i + 0.2, w + 0.02, f"{w*100:.0f}%", ha="center", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("_", "\n", 1) for r in rules], fontsize=6.5)
        ax.set_ylabel("violation rate among checkable plans")
        ax.set_title("Stage 6 - deterministic domain validator: violation rate per rule, "
                     "paired before/after feedback (arm D, 3 seeds)", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(F, "stage6_constraint_violations.png"))
        plt.close(fig)


def fig_failures(f_syn, f_hw):
    have = [(n, f) for n, f in [("synthetic", f_syn), ("handwritten", f_hw)] if f]
    if not have:
        return
    fig, axes = plt.subplots(1, len(have), figsize=(5.6 * len(have), 3.8), squeeze=False)
    for ax, (nm, f) in zip(axes[0], have):
        sh = f["share"]
        ks = sorted(sh, key=lambda k: -sh[k])
        cols = ["#b4453c" if k == "eval_set_defect" else "#3b6ea5" for k in ks]
        ax.barh(np.arange(len(ks)), [sh[k] for k in ks], color=cols)
        ax.set_yticks(np.arange(len(ks)))
        ax.set_yticklabels([k.replace("_", " ") for k in ks], fontsize=7)
        ax.invert_yaxis()
        for i, k in enumerate(ks):
            ax.text(sh[k] + 0.01, i, f"{sh[k]*100:.0f}%", va="center", fontsize=7)
        ax.set_xlim(0, max(sh.values()) * 1.25)
        ax.set_xlabel("share of analysed failures")
        ax.set_title(f"{nm}: {f['n_failures_at_recall5']}/{f['n_queries']} queries fail "
                     f"@recall5,\n{f['n_sampled_for_analysis']} analysed "
                     f"(red = benchmark defect, not a retrieval error)", fontsize=8)
    fig.suptitle("Stage 4 - failure modes after reranking", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "stage4_failure_modes.png"))
    plt.close(fig)


def fig_stage7(s7):
    if not s7:
        return
    cells = s7.get("7_1_chunk_grid", {}).get("cells", {})
    if cells:
        fig, ax = plt.subplots(figsize=(7.6, 3.4))
        names = list(cells)
        for key, col, mk in [("synthetic|BM25", "#3b6ea5", "o"),
                             ("synthetic|MiniLM-zeroshot", "#c26b3f", "s"),
                             ("handwritten|BM25", "#7fa8d0", "^"),
                             ("handwritten|MiniLM-zeroshot", "#e0a882", "d")]:
            v = [cells[n][key]["recall@5"]["mean"] for n in names if key in cells[n]]
            e = [cells[n][key]["recall@5"]["std"] for n in names if key in cells[n]]
            if v:
                ax.errorbar(np.arange(len(v)), v, yerr=e, marker=mk, ms=4, lw=1.2,
                            capsize=2.5, label=key, color=col)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels([n.replace(",", "\n") for n in names], fontsize=6.5)
        ax.set_ylabel("Recall@5 (parent-document level)")
        ax.set_title("Stage 7.1 - chunk size x overlap ablation", fontsize=9)
        ax.legend(fontsize=6.5)
        fig.tight_layout()
        fig.savefig(os.path.join(F, "stage7_chunk_grid.png"))
        plt.close(fig)

    pf = s7.get("7_2_metadata_prefilter", {})
    qs = [k for k in pf if not k.startswith("_")]
    if qs:
        fig, axes = plt.subplots(1, len(qs), figsize=(5.2 * len(qs), 3.4), squeeze=False)
        for ax, q in zip(axes[0], qs):
            blk = pf[q]
            arms = sorted({k.split("|")[1] for k in blk if "|" in k})
            conds = ["none", "rule", "oracle"]
            x = np.arange(len(conds))
            for j, arm in enumerate(arms):
                v = [blk[f"{c}|{arm}"]["recall@5"]["mean"] for c in conds if f"{c}|{arm}" in blk]
                e = [blk[f"{c}|{arm}"]["recall@5"]["std"] for c in conds if f"{c}|{arm}" in blk]
                ax.bar(x + (j - 0.5) * 0.36, v, 0.36, yerr=e, label=arm, capsize=3,
                       error_kw={"lw": 0.8})
            for j, arm in enumerate(arms):
                for i, c in enumerate(conds):
                    k = f"{c}|{arm}"
                    if k in blk:
                        ax.text(i + (j - 0.5) * 0.36, 0.02,
                                f"pool\n{blk[k]['mean_searchable_fraction']*100:.0f}%",
                                ha="center", fontsize=5.5, color="white")
            ax.set_xticks(x)
            ax.set_xticklabels(["no filter", "rule filter", "oracle filter\n(upper bound)"],
                               fontsize=7)
            ax.set_ylabel("Recall@5")
            ax.set_title(f"{q} query set", fontsize=8.5)
            ax.legend(fontsize=6.5)
        fig.suptitle("Stage 7.2 - metadata pre-filtering", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(os.path.join(F, "stage7_metadata_prefilter.png"))
        plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 100); ax.set_ylim(0, 52)

    def box(x, y, w, h, t, fc, fs=7.2):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#333", lw=0.9, zorder=2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, zorder=3)

    def arr(x1, y1, x2, y2, t="", style="-|>"):
        ax.annotate("", (x2, y2), (x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle=style, lw=1.1, color="#333"))
        if t:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.0, t, ha="center", fontsize=6.2)

    ax.text(50, 50, "Fitness assistant: two-stage retrieval + schema- and constraint-guarded "
                    "structured generation", ha="center", fontsize=10.5, weight="bold")
    box(1, 38, 15, 7, "User query\n(free text)", "#eef3f8")
    box(1, 24, 15, 8, "User profile\n(weight, goal, injury,\nequipment, loads)", "#eef3f8")

    box(20, 38, 17, 7, "Stage 1 recall\nBM25 + dense two-tower\n(RRF / weighted fusion)", "#d8e6f3")
    box(41, 38, 15, 7, "top-100\ncandidates", "#f2f2f2")
    box(60, 38, 17, 7, "Stage 2 rerank\nBERT cross-encoder\n(top-K, K in 10..100)", "#d8e6f3")
    box(81, 38, 17, 7, "top-5 evidence\npassages", "#f2f2f2")

    box(30, 22, 22, 8, "LLM plan generator\nqwen2.5-14b-instruct-q4km\n(profile + schema + evidence)",
        "#f6e8d8")
    box(58, 22, 17, 8, "JSON Schema\nvalidator\n(Draft 2020-12)", "#e3f0e3")
    box(79, 22, 19, 8, "Domain constraint\nvalidator (R1-R7)\ndeterministic code", "#e3f0e3")
    box(58, 6, 40, 7, "Structured DailyFitnessPlan payload -> written into the app\n"
                      "(training log + food diary)", "#dff0df")

    arr(16, 41.5, 20, 41.5)
    arr(37, 41.5, 41, 41.5)
    arr(56, 41.5, 60, 41.5)
    arr(77, 41.5, 81, 41.5)
    arr(88, 38, 52, 30, "evidence")
    arr(16, 28, 30, 27, "profile")
    arr(52, 26, 58, 26)
    arr(75, 26, 79, 26)
    arr(88, 22, 88, 13)
    ax.annotate("", (66, 22), (66, 17), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#b4453c"))
    ax.annotate("", (66, 17), (41, 17), arrowprops=dict(arrowstyle="-", lw=1.1, color="#b4453c"))
    ax.annotate("", (41, 17), (41, 22), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#b4453c"))
    ax.text(53, 15.6, "repair feedback loop (max 2 rounds each):\n"
                      "schema errors  -> arm C     domain violations -> arm D",
            ha="center", va="top", fontsize=6.4, color="#b4453c")
    ax.text(50, 1.5, "Evaluated in this repo: stage-1/stage-2 ablation (stage 2-3), failure "
                     "taxonomy (stage 4), schema conformance (stage 5), domain-constraint "
                     "violation rates (stage 6), chunking + metadata filters (stage 7).",
            ha="center", fontsize=6.4, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(F, "architecture.png"))
    plt.close(fig)


def main():
    s2, s3 = load("stage2_retrieval.json"), load("stage3_ce_fullunfreeze.json")
    fig_architecture()
    fig_stage2(s2)
    fig_rerank(s2, s3)
    fig_latency(s2, s3)
    fig_stage56(load("stage5_structured_output.json"), load("stage6_constraints.json"))
    fig_failures(load("stage4_failures_synthetic.json"), load("stage4_failures_handwritten.json"))
    fig_stage7(load("stage7_retrieval_upgrades.json"))
    print("figures:", sorted(os.listdir(F)))


if __name__ == "__main__":
    main()
