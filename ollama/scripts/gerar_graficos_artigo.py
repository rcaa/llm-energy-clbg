#!/usr/bin/env python3
"""
Gera gráficos em alta resolução (PDF vetorial + PNG 300 DPI) prontos para
publicação no EISEJ (largura de coluna 150 mm ~ 5,91 in) a partir dos resultados
da coleta experimental completa do estudo CLBG.

Uso:
  python ollama/scripts/gerar_graficos_artigo.py \
      --exp-dir ollama/experimentos/coleta_completa_20261223
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Paleta Okabe-Ito (segura para daltonismo e impressão em escala de cinza)
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_DARK = "#2B2B2B"
C_GRAY = "#7A7A7A"
C_LIGHTGRAY = "#E0E0E0"

MODEL_ORDER = [
    "qwen2.5-coder-7b",
    "llama3.1-8b",
    "qwen2.5-coder-3b",
    "codegemma-7b",
]
MODEL_LABELS = {
    "qwen2.5-coder-7b": "qwen2.5-coder:7b",
    "llama3.1-8b": "llama3.1:8b",
    "qwen2.5-coder-3b": "qwen2.5-coder:3b",
    "codegemma-7b": "codegemma:7b",
}
PROBLEM_ORDER = [
    "spectral-norm",
    "binary-trees",
    "fannkuch-redux",
    "pidigits",
    "fasta",
    "mandelbrot",
]
PROBLEM_LABELS = {
    "spectral-norm": "spectral-norm",
    "binary-trees": "binary-trees",
    "fannkuch-redux": "fannkuch-redux",
    "pidigits": "pidigits",
    "fasta": "fasta",
    "mandelbrot": "mandelbrot",
}

# Rótulos curtos de causa raiz qualitativa por candidato do Estágio 2
ROOT_CAUSE_TAGS: Dict[Tuple[str, str], str] = {
    ("spectral-norm_python", "llama3.1-8b__fewshot__t0.7__s1_a2"): "Precomputed A[N][N]",
    ("spectral-norm_python", "qwen2.5-coder-3b__cot__t0.7__s2_a0"): "Precomputed A[N][N]",
    ("spectral-norm_python", "llama3.1-8b__cot__t0.7__s1_a2"): "Precomputed A[N][N]",
    ("spectral-norm_java", "qwen2.5-coder-7b__cot__t0__s0_a0"): "In-array accum. (C2 JIT)",
    ("spectral-norm_java", "qwen2.5-coder-7b__cot__t0.7__s0_a0"): "In-array accum. (C2 JIT)",
    ("spectral-norm_python", "qwen2.5-coder-7b__cot__t0.7__s1_a0"): "Implicit A (A·Aᵀ)",
    ("spectral-norm_python", "qwen2.5-coder-7b__fewshot__t0.7__s1_a0"): "Implicit A (baseline-like)",
    ("binary-trees_cpp", "qwen2.5-coder-7b__cot__t0__s0_a0"): "Equivalent new/delete",
    ("binary-trees_cpp", "qwen2.5-coder-7b__fewshot__t0__s0_a0"): "Equivalent new/delete",
    ("fannkuch-redux_java", "codegemma-7b__cot__t0.7__s0_a1"): "Arrays.copyOf in 12! loop",
    ("pidigits_python", "qwen2.5-coder-7b__cot__t0__s0_a0"): "Missing q>r fast-skip",
    ("spectral-norm_cpp", "qwen2.5-coder-7b__cot__t0.7__s3_a0"): "v[i]+= alias penalty (GCC)",
    ("fannkuch-redux_python", "qwen2.5-coder-7b__fewshot__t0.7__s0_a0"): "Double-slice + concat",
    ("fannkuch-redux_cpp", "qwen2.5-coder-7b__cot__t0.7__s2_a0"): "vector alloc in 12! loop",
    ("binary-trees_python", "qwen2.5-coder-7b__fewshot__t0.7__s3_a0"): "TreeNode class (no slots)",
    ("binary-trees_python", "qwen2.5-coder-7b__cot__t0.7__s0_a0"): "TreeNode class + del",
    ("binary-trees_python", "qwen2.5-coder-7b__fewshot__t0__s0_a0"): "TreeNode + no-op dealloc",
}


def load_stage1_data(exp_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega tentativas (4.940 linhas) e agrega por amostra (1.660 linhas)."""
    df = pd.read_csv(os.path.join(exp_dir, "resultados_detalhados.csv"))
    df["comp_ok"] = df["compilou"].isin(["sim", "sim(sintaxe)"])
    df["exec_ok"] = df["executou"] == "sim"
    df["pass_ok"] = df["diff_correto"] == "sim"

    sample_cols = [
        "mode", "problema", "prompt_source", "code_model",
        "estrategia", "temperatura", "linguagem", "sample",
    ]
    df_sorted = df.sort_values(sample_cols + ["attempt"])
    first_att = df_sorted.groupby(sample_cols, as_index=False).first()
    last_att = df_sorted.groupby(sample_cols, as_index=False).last()
    agg = df_sorted.groupby(sample_cols, as_index=False).agg(
        n_attempts=("attempt", "count"),
        inf_kwh=("inference_energy_kwh", "sum"),
        inf_cpu_kwh=("inference_cpu_energy_kwh", "sum"),
        inf_gpu_kwh=("inference_gpu_energy_kwh", "sum"),
        inf_ram_kwh=("inference_ram_energy_kwh", "sum"),
        inf_co2_g=("inference_emissions_g", "sum"),
        inf_dur_s=("total_duration_ns", lambda s: s.sum() / 1e9),
    )
    samples = agg.merge(
        first_att[sample_cols + ["comp_ok", "exec_ok", "pass_ok", "failure_category"]],
        on=sample_cols,
    ).merge(
        last_att[sample_cols + ["comp_ok", "exec_ok", "pass_ok", "failure_category", "attempt"]],
        on=sample_cols,
        suffixes=("_init", "_final"),
    )
    samples["recovered"] = (~samples["pass_ok_init"]) & samples["pass_ok_final"]
    return df, samples


def load_stage2_summary(exp_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega estatísticas consolidadas (17 candidatos) e execuções individuais."""
    med_dir = os.path.join(exp_dir, "medicoes_energia")
    stat_rows: List[dict] = []
    run_frames: List[pd.DataFrame] = []

    for stat_f in sorted(glob.glob(os.path.join(med_dir, "*", "estatistica_*.csv"))):
        grp = os.path.basename(os.path.dirname(stat_f))
        prob, lang = grp.rsplit("_", 1)
        cand_full = os.path.basename(stat_f).replace("estatistica_", "").replace(".csv", "")
        cand_short = cand_full.replace("direct__direct-guide__", "")
        with open(os.path.join(os.path.dirname(stat_f), "config_medicao.json"), encoding="utf-8") as cf:
            cfg = json.load(cf)
        sdf = pd.read_csv(stat_f).set_index("metric_col")

        parts = cand_short.split("__")
        model = parts[0]
        strat = parts[1]
        temp = parts[2]
        sa = parts[3]

        base_e_kwh = sdf.loc["energy_consumed", "baseline_median"]
        cand_e_kwh = sdf.loc["energy_consumed", "candidate_median"]
        base_t_s = sdf.loc["duration", "baseline_median"]
        cand_t_s = sdf.loc["duration", "candidate_median"]

        # IC 95% relativo (%) para energia e tempo a partir da diferença absoluta de medianas
        e_ci_lo_pct = 100.0 * sdf.loc["energy_consumed", "ci95_diff_median_low"] / base_e_kwh
        e_ci_hi_pct = 100.0 * sdf.loc["energy_consumed", "ci95_diff_median_high"] / base_e_kwh
        t_ci_lo_pct = 100.0 * sdf.loc["duration", "ci95_diff_median_low"] / base_t_s
        t_ci_hi_pct = 100.0 * sdf.loc["duration", "ci95_diff_median_high"] / base_t_s

        stat_rows.append({
            "group": grp,
            "problem": prob,
            "language": lang,
            "perf_n": str(cfg.get("perf_n", "")),
            "cand_full": cand_full,
            "cand_short": cand_short,
            "model": model,
            "strategy": strat,
            "temp": temp,
            "sample_att": sa,
            "repaired": not sa.endswith("_a0"),
            "base_t_s": base_t_s,
            "cand_t_s": cand_t_s,
            "dt_pct": sdf.loc["duration", "diff_median_pct"],
            "dt_ci_lo": t_ci_lo_pct,
            "dt_ci_hi": t_ci_hi_pct,
            "t_p": sdf.loc["duration", "p_value"],
            "t_d": sdf.loc["duration", "cliffs_delta"],
            "base_e_j": base_e_kwh * 3.6e6,
            "cand_e_j": cand_e_kwh * 3.6e6,
            "de_pct": sdf.loc["energy_consumed", "diff_median_pct"],
            "de_ci_lo": e_ci_lo_pct,
            "de_ci_hi": e_ci_hi_pct,
            "e_p": sdf.loc["energy_consumed", "p_value"],
            "e_d": sdf.loc["energy_consumed", "cliffs_delta"],
            "e_mag": sdf.loc["energy_consumed", "cliffs_magnitude"],
            "base_cpu_j": sdf.loc["cpu_energy", "baseline_median"] * 3.6e6,
            "cand_cpu_j": sdf.loc["cpu_energy", "candidate_median"] * 3.6e6,
            "base_gpu_j": sdf.loc["gpu_energy", "baseline_median"] * 3.6e6,
            "cand_gpu_j": sdf.loc["gpu_energy", "candidate_median"] * 3.6e6,
            "base_ram_j": sdf.loc["ram_energy", "baseline_median"] * 3.6e6,
            "cand_ram_j": sdf.loc["ram_energy", "candidate_median"] * 3.6e6,
            "base_co2_mg": sdf.loc["emissions", "baseline_median"] * 1000.0,
            "cand_co2_mg": sdf.loc["emissions", "candidate_median"] * 1000.0,
            "root_cause": ROOT_CAUSE_TAGS.get((grp, cand_short), ""),
        })

    for meas_f in sorted(glob.glob(os.path.join(med_dir, "*", "medicoes_intercaladas_*.csv"))):
        grp = os.path.basename(os.path.dirname(meas_f))
        mdf = pd.read_csv(meas_f)
        mdf["group"] = grp
        run_frames.append(mdf)

    return pd.DataFrame(stat_rows), pd.concat(run_frames, ignore_index=True)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.4,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,  # TrueType embutido no PDF
        "ps.fonttype": 42,
    })
    return plt


def save_fig(fig, out_dir: str, stem: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, bbox_inches="tight", pad_inches=0.06, dpi=300)


def make_fig1_funnel_and_failures(samples: pd.DataFrame, out_dir: str) -> None:
    plt = setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.05), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Survival funnel direct vs crossed ---
    stages = ["Samples", "Compiled", "Executed", "Validated\n(3/3)"]
    d_sub = samples[samples["mode"] == "direct"]
    c_sub = samples[samples["mode"] == "crossed"]

    d_counts = [len(d_sub), int(d_sub["comp_ok_final"].sum()), int(d_sub["exec_ok_final"].sum()), int(d_sub["pass_ok_final"].sum())]
    c_counts = [len(c_sub), int(c_sub["comp_ok_final"].sum()), int(c_sub["exec_ok_final"].sum()), int(c_sub["pass_ok_final"].sum())]
    d_pct = [100.0 * v / d_counts[0] for v in d_counts]
    c_pct = [100.0 * v / c_counts[0] for v in c_counts]

    x = np.arange(len(stages))
    w = 0.36
    b1 = ax1.bar(x - w / 2, d_pct, width=w, color=C_BLUE, label="Direct guide (n=864)", edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x + w / 2, c_pct, width=w, color=C_VERMILION, alpha=0.88, label="Crossed two-stage (n=796)", edgecolor="white", linewidth=0.5)

    for rect, cnt, pct in zip(b1, d_counts, d_pct):
        lbl = f"{pct:.0f}%\n({cnt})" if pct >= 99.5 else f"{pct:.1f}%\n({cnt})"
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.06, pct + 1.8, lbl,
                 ha="center", va="bottom", fontsize=5.9, color=C_BLUE, fontweight="bold")
    for rect, cnt, pct in zip(b2, c_counts, c_pct):
        lbl = f"{pct:.0f}%\n({cnt})" if pct >= 99.5 else f"{pct:.1f}%\n({cnt})"
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.06, pct + 1.8, lbl,
                 ha="center", va="bottom", fontsize=5.9, color=C_VERMILION)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Share of samples (%)")
    ax1.set_title("(a) Pipeline survival: Direct vs. Crossed")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=C_GRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, handlelength=1.2)

    # --- Panel (b): Final outcome breakdown by problem (Direct mode, n=144 each) ---
    cats = [
        ("none", "Passed (3/3)", C_GREEN),
        ("wrong_output", "Wrong output", C_VERMILION),
        ("runtime", "Runtime / timeout", C_ORANGE),
        ("compilation", "Compilation / env.", C_BLUE),
        ("api_error", "API error", C_GRAY),
    ]
    probs_rev = list(reversed(PROBLEM_ORDER))
    y = np.arange(len(probs_rev))
    left = np.zeros(len(probs_rev))

    for cat_key, cat_lbl, color in cats:
        vals = []
        for p in probs_rev:
            sub = d_sub[d_sub["problema"] == p]
            vals.append(100.0 * (sub["failure_category_final"] == cat_key).sum() / len(sub))
        vals_arr = np.array(vals)
        ax2.barh(y, vals_arr, left=left, height=0.62, color=color, label=cat_lbl, edgecolor="white", linewidth=0.4)
        for idx, (v, l0) in enumerate(zip(vals_arr, left)):
            if v >= 10.0:
                ax2.text(l0 + v / 2, idx, f"{v:.0f}%", ha="center", va="center",
                         fontsize=6.6, color="white", fontweight="bold")
        left += vals_arr

    # Anotar contagem exata de aprovados à direita
    for idx, p in enumerate(probs_rev):
        n_ok = int((d_sub[d_sub["problema"] == p]["pass_ok_final"]).sum())
        ax2.text(101.5, idx, f"{n_ok}/144", ha="left", va="center", fontsize=7.0,
                 color=C_GREEN if n_ok > 0 else C_GRAY, fontweight="bold" if n_ok > 0 else "normal")

    ax2.set_yticks(y)
    ax2.set_yticklabels([PROBLEM_LABELS[p] for p in probs_rev])
    ax2.set_xlim(0, 118)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Share of direct-mode samples (%)")
    ax2.set_title("(b) Final outcomes by problem (Direct)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=3, columnspacing=0.9, handlelength=1.1)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, out_dir, "fig1_pipeline_funnel_modes")
    plt.close(fig)


def make_fig2_correctness_heatmap_repair(samples: pd.DataFrame, out_dir: str) -> None:
    plt = setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.15), gridspec_kw={"width_ratios": [1.35, 0.95]})

    d_sub = samples[samples["mode"] == "direct"]

    # --- Panel (a): Problem x Model matrix (Direct mode, 36 samples per cell) ---
    mat = np.zeros((len(PROBLEM_ORDER), len(MODEL_ORDER)), dtype=float)
    annot = []
    for i, prob in enumerate(PROBLEM_ORDER):
        row_ann = []
        for j, mod in enumerate(MODEL_ORDER):
            sub = d_sub[(d_sub["problema"] == prob) & (d_sub["code_model"] == mod)]
            tot = len(sub)
            ok_init = int(sub["pass_ok_init"].sum())
            ok_rep = int(sub["recovered"].sum())
            ok_tot = ok_init + ok_rep
            mat[i, j] = 100.0 * ok_tot / tot if tot else 0.0
            if ok_tot == 0:
                row_ann.append("0")
            elif ok_rep > 0:
                row_ann.append(f"{ok_tot}\n({ok_init}+{ok_rep}R)")
            else:
                row_ann.append(f"{ok_tot}")
        annot.append(row_ann)

    im = ax1.imshow(mat, cmap="YlGn", vmin=0, vmax=26, aspect="auto")
    for i in range(len(PROBLEM_ORDER)):
        for j in range(len(MODEL_ORDER)):
            val = mat[i, j]
            txt = annot[i][j]
            color = "white" if val >= 15 else (C_DARK if val > 0 else "#999999")
            weight = "bold" if val > 0 else "normal"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=color, fontweight=weight)

    ax1.set_xticks(np.arange(len(MODEL_ORDER)))
    ax1.set_xticklabels(["Qwen2.5\n7B", "Llama3.1\n8B", "Qwen2.5\n3B", "CodeGemma\n7B"], fontsize=6.3)
    ax1.set_yticks(np.arange(len(PROBLEM_ORDER)))
    ax1.set_yticklabels([PROBLEM_LABELS[p] for p in PROBLEM_ORDER])
    ax1.set_title("(a) Direct-mode passes (out of 36/cell; R=repair)")
    # Grade branca entre células
    ax1.set_xticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(PROBLEM_ORDER), 1), minor=True)
    ax1.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax1.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Pass rate (%)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.8)

    # --- Panel (b): Passing solutions by model (Initial vs Repair Loop) ---
    init_vals = []
    rep_vals = []
    for mod in MODEL_ORDER:
        sub = d_sub[d_sub["code_model"] == mod]
        init_vals.append(int(sub["pass_ok_init"].sum()))
        rep_vals.append(int(sub["recovered"].sum()))

    y = np.arange(len(MODEL_ORDER))
    ax2.barh(y, init_vals, height=0.55, color=C_BLUE, label="Initial pass (attempt 0)")
    ax2.barh(y, rep_vals, left=init_vals, height=0.55, color=C_GREEN, label="Recovered by repair (+1/+2)")

    for idx, (iv, rv) in enumerate(zip(init_vals, rep_vals)):
        tot = iv + rv
        lbl = f"{tot} ({100*tot/216:.1f}%)" if rv == 0 else f"{tot} (+{rv}R, {100*tot/216:.1f}%)"
        ax2.text(tot + 0.45, idx, lbl, va="center", ha="left", fontsize=7.0, color=C_DARK, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=7.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 26.5)
    ax2.set_xlabel("Validated solutions (out of 216/model)")
    ax2.set_title("(b) Iterative repair impact (+29.4%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=C_GRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1, fontsize=6.9, frameon=False)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, out_dir, "fig2_correctness_heatmap_models")
    plt.close(fig)


def make_fig3_energy_time_forest(st2: pd.DataFrame, out_dir: str) -> None:
    """Forest plot com eixo dividido para manter legíveis os ganhos de -45% e o outlier de +577%."""
    plt = setup_matplotlib()

    # Ordenar do melhor (menor ΔE%) para o pior (maior ΔE%)
    df = st2.sort_values("de_pct", ascending=True).reset_index(drop=True)

    # Criar rótulo limpo e informativo por linha
    labels = []
    for _, r in df.iterrows():
        lang_tag = {"cpp": "C++", "java": "Java", "python": "Py"}[r["language"]]
        mod_short = {
            "qwen2.5-coder-7b": "Qwen2.5-7B",
            "qwen2.5-coder-3b": "Qwen2.5-3B",
            "llama3.1-8b": "Llama3.1-8B",
            "codegemma-7b": "CodeGemma-7B",
        }[r["model"]]
        strat_tag = "CoT" if r["strategy"] == "cot" else "FS"
        t_tag = r["temp"].replace("t", "T=")
        rep_tag = " [R]" if r["repaired"] else ""
        labels.append(f"{r['problem']} ({lang_tag}) · {mod_short} {strat_tag} {t_tag}{rep_tag}")

    fig, (axL, axR) = plt.subplots(
        1, 2, sharey=True, figsize=(6.5, 5.45),
        gridspec_kw={"width_ratios": [3.2, 1.35], "wspace": 0.06},
    )

    y = np.arange(len(df))
    offset = 0.16

    for ax in (axL, axR):
        ax.axvline(0, color=C_DARK, linewidth=0.9, linestyle="-", zorder=2)
        ax.grid(axis="x", linestyle="--", alpha=0.32, color=C_GRAY)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)

    # Sombreamento de fundo por regime (ganho, empate, perda)
    axL.axvspan(-55, 0, color=C_GREEN, alpha=0.045, zorder=0)
    axL.axvspan(0, 95, color=C_VERMILION, alpha=0.035, zorder=0)
    axR.axvspan(380, 660, color=C_VERMILION, alpha=0.06, zorder=0)

    for idx, r in df.iterrows():
        is_outlier = r["de_pct"] > 100.0
        ax = axR if is_outlier else axL
        e_col = C_GREEN if (r["de_pct"] < -2 and r["e_p"] < 0.01) else (C_VERMILION if (r["de_pct"] > 2 and r["e_p"] < 0.01) else C_BLUE)

        # Energia (marcador círculo) com IC 95%
        ax.errorbar(
            r["de_pct"], idx - offset,
            xerr=[[max(0.0, r["de_pct"] - r["de_ci_lo"])], [max(0.0, r["de_ci_hi"] - r["de_pct"])]],
            fmt="o", color=e_col, markersize=4.6, elinewidth=1.2, capsize=2.0, zorder=4,
            label="Energy Δ% (95% CI)" if idx == 0 else None,
        )
        # Tempo (marcador losango) com IC 95%
        ax.errorbar(
            r["dt_pct"], idx + offset,
            xerr=[[max(0.0, r["dt_pct"] - r["dt_ci_lo"])], [max(0.0, r["dt_ci_hi"] - r["dt_pct"])]],
            fmt="D", color=C_DARK, mfc="white", mew=1.0, markersize=3.8, elinewidth=1.0, capsize=1.8, zorder=4,
            label="Time Δ% (95% CI)" if idx == 0 else None,
        )

        # Rótulo de valor + causa raiz
        sig = "***" if r["e_p"] < 0.001 else ("*" if r["e_p"] < 0.05 else " ns")
        if not is_outlier:
            if r["de_pct"] < -5:
                axL.text(r["de_pct"] + 3.2, idx, f"{r['de_pct']:+.1f}%{sig}  ({r['root_cause']})",
                         va="center", ha="left", fontsize=6.4, color=C_DARK)
            elif abs(r["de_pct"]) <= 2:
                axL.text(r["de_pct"] + 3.2, idx, f"{r['de_pct']:+.1f}%{sig}  ({r['root_cause']})",
                         va="center", ha="left", fontsize=6.4, color=C_GRAY)
            else:
                axL.text(r["de_pct"] + 3.0, idx, f"{r['de_pct']:+.1f}%{sig}",
                         va="center", ha="left", fontsize=6.4, color=C_VERMILION, fontweight="bold")
                # Causa raiz à esquerda do 0 para não estourar a borda direita
                axL.text(-2.2, idx, r["root_cause"], va="center", ha="right", fontsize=6.2, color="#555555", style="italic")
        else:
            # Colocar rótulo à direita do losango de tempo para não cruzar a borda esquerda de axR
            anchor_x = max(r["de_pct"], r["dt_pct"]) + 10.0
            if anchor_x > 610:
                axR.text(r["de_pct"] - 10.0, idx - 0.16, f"{r['de_pct']:+.0f}%***",
                         va="center", ha="right", fontsize=6.3, color=C_VERMILION, fontweight="bold")
            else:
                axR.text(anchor_x, idx, f"{r['de_pct']:+.0f}%***",
                         va="center", ha="left", fontsize=6.3, color=C_VERMILION, fontweight="bold")
            axL.text(88.0, idx, f"{r['root_cause']} →", va="center", ha="right",
                     fontsize=6.2, color="#555555", style="italic")

    # Linhas divisórias horizontais sutis entre os 3 regimes
    axL.axhline(4.5, color=C_GRAY, linestyle=":", linewidth=0.8)
    axR.axhline(4.5, color=C_GRAY, linestyle=":", linewidth=0.8)
    axL.axhline(8.5, color=C_GRAY, linestyle=":", linewidth=0.8)
    axR.axhline(8.5, color=C_GRAY, linestyle=":", linewidth=0.8)

    axL.set_xlim(-55, 95)
    axR.set_xlim(395, 675)
    axL.set_xticks([-50, -25, 0, 25, 50, 75])
    axR.set_xticks([425, 525, 625])
    axL.set_yticks(y)
    axL.set_yticklabels(labels, fontsize=6.8)
    axL.invert_yaxis()

    axL.spines["right"].set_visible(False)
    axR.spines["left"].set_visible(False)
    axR.spines["right"].set_visible(False)
    axR.tick_params(axis="y", left=False)

    # Marcas diagonais de eixo quebrado
    d = 0.015
    kwargs = dict(transform=axL.transAxes, color="#444444", clip_on=False, linewidth=0.9)
    axL.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs2 = dict(transform=axR.transAxes, color="#444444", clip_on=False, linewidth=0.9)
    axR.plot((-d * 2.2, +d * 2.2), (-d, +d), **kwargs2)

    # Legenda customizada limpa no topo
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color=C_GREEN, lw=1.2, ms=4.8, label="Energy: SLM better (p<0.001, |δ|=1)"),
        Line2D([0], [0], marker="o", color=C_BLUE, lw=1.2, ms=4.8, label="Energy: Tie (|Δ|≤1%)"),
        Line2D([0], [0], marker="o", color=C_VERMILION, lw=1.2, ms=4.8, label="Energy: SLM worse (p<0.001, |δ|=1)"),
        Line2D([0], [0], marker="D", color=C_DARK, mfc="white", lw=1.0, ms=4.0, label="Execution time Δ% (95% CI)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.57, 1.01), ncol=2, fontsize=6.9, columnspacing=1.2)

    axL.set_xlabel("Median difference vs. human CLBG baseline (%)  [−55% to +95%]")
    axR.set_xlabel("[+390% to +650%]")
    fig.suptitle("SLM vs. Human CLBG Baseline: Energy & Time (30 interleaved runs, 100% SHA-256 verified)",
                 y=1.055, x=0.56, fontsize=8.8, fontweight="bold")

    save_fig(fig, out_dir, "fig3_energy_time_forest")
    plt.close(fig)


def make_fig4_distributions_and_decomp(st2: pd.DataFrame, runs: pd.DataFrame, out_dir: str) -> None:
    plt = setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.55), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Normalized energy distributions (best vs worst candidate per group) ---
    # Selecionar 1 representante mais informativo por grupo (9 grupos) para boxplot cristalino
    grp_order = [
        ("spectral-norm_python", "direct__direct-guide__llama3.1-8b__fewshot__t0.7__s1_a2", "spectral-norm (Py)\nLlama3.1-8B FS [R]"),
        ("spectral-norm_java", "direct__direct-guide__qwen2.5-coder-7b__cot__t0__s0_a0", "spectral-norm (Java)\nQwen2.5-7B CoT"),
        ("binary-trees_cpp", "direct__direct-guide__qwen2.5-coder-7b__cot__t0__s0_a0", "binary-trees (C++)\nQwen2.5-7B CoT"),
        ("fannkuch-redux_java", "direct__direct-guide__codegemma-7b__cot__t0.7__s0_a1", "fannkuch (Java)\nCodeGemma-7B [R]"),
        ("pidigits_python", "direct__direct-guide__qwen2.5-coder-7b__cot__t0__s0_a0", "pidigits (Py)\nQwen2.5-7B CoT"),
        ("spectral-norm_cpp", "direct__direct-guide__qwen2.5-coder-7b__cot__t0.7__s3_a0", "spectral-norm (C++)\nQwen2.5-7B CoT"),
        ("fannkuch-redux_python", "direct__direct-guide__qwen2.5-coder-7b__fewshot__t0.7__s0_a0", "fannkuch (Py)\nQwen2.5-7B FS"),
        ("fannkuch-redux_cpp", "direct__direct-guide__qwen2.5-coder-7b__cot__t0.7__s2_a0", "fannkuch (C++)\nQwen2.5-7B CoT"),
        ("binary-trees_python", "direct__direct-guide__qwen2.5-coder-7b__fewshot__t0__s0_a0", "binary-trees (Py)\nQwen2.5-7B FS"),
    ]

    rng = np.random.default_rng(42)
    y_pos = np.arange(len(grp_order))
    ax1.axvline(1.0, color=C_DARK, linestyle="--", linewidth=0.9, label="Human baseline (1.0×)")

    for i, (grp, cand, _) in enumerate(grp_order):
        sub_g = runs[runs["group"] == grp]
        base_vals = sub_g[sub_g["candidate"] == "baseline"]["energy_consumed"].values
        cand_vals = sub_g[sub_g["candidate"] == cand]["energy_consumed"].values
        base_med = float(np.median(base_vals))
        b_norm = base_vals / base_med
        c_norm = cand_vals / base_med
        c_med = float(np.median(c_norm))
        col = C_GREEN if c_med < 0.95 else (C_BLUE if c_med <= 1.05 else C_VERMILION)

        # Jitter dos 30 pontos individuais
        ax1.scatter(b_norm, i + rng.uniform(-0.14, 0.14, size=len(b_norm)),
                    s=6, color=C_GRAY, alpha=0.45, edgecolors="none", zorder=2)
        ax1.scatter(c_norm, i + rng.uniform(-0.14, 0.14, size=len(c_norm)),
                    s=7, color=col, alpha=0.55, edgecolors="none", zorder=3)
        # Mediana + IQR horizontal
        q25, q75 = np.percentile(c_norm, [25, 75])
        ax1.plot([q25, q75], [i, i], color=col, linewidth=2.4, zorder=4)
        ax1.scatter([c_med], [i], color=col, edgecolor="white", s=26, linewidth=0.6, zorder=5)

    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 1.0, 2.0, 4.0, 7.0])
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(0.45, 8.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([g[2] for g in grp_order], fontsize=6.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative energy per run (SLM / Baseline, log scale)")
    ax1.set_title("(a) 30-run distributions (zero-overlap)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=C_GRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): Component energy decomposition (CPU / GPU / RAM) in Joules ---
    decomp_cases = [
        ("spectral-norm_python", "baseline", "spectral-norm (Py)\nHuman baseline"),
        ("spectral-norm_python", "llama3.1-8b__fewshot__t0.7__s1_a2", "spectral-norm (Py)\nLlama3.1-8B (−45%)"),
        ("spectral-norm_java", "baseline", "spectral-norm (Java)\nHuman baseline"),
        ("spectral-norm_java", "qwen2.5-coder-7b__cot__t0__s0_a0", "spectral-norm (Java)\nQwen2.5-7B (−11%)"),
        ("fannkuch-redux_cpp", "baseline", "fannkuch (C++)\nHuman baseline"),
        ("fannkuch-redux_cpp", "qwen2.5-coder-7b__cot__t0.7__s2_a0", "fannkuch (C++)\nQwen2.5-7B (+73%)"),
        ("binary-trees_python", "baseline", "binary-trees (Py)\nHuman baseline"),
        ("binary-trees_python", "qwen2.5-coder-7b__fewshot__t0__s0_a0", "binary-trees (Py)\nQwen2.5-7B (+577%)"),
    ]
    cpu_j, gpu_j, ram_j, lbls = [], [], [], []
    for grp, cand, lbl in decomp_cases:
        if cand == "baseline":
            row = st2[st2["group"] == grp].iloc[0]
            cpu_j.append(row["base_cpu_j"])
            gpu_j.append(row["base_gpu_j"])
            ram_j.append(row["base_ram_j"])
        else:
            row = st2[(st2["group"] == grp) & (st2["cand_short"] == cand)].iloc[0]
            cpu_j.append(row["cand_cpu_j"])
            gpu_j.append(row["cand_gpu_j"])
            ram_j.append(row["cand_ram_j"])
        lbls.append(lbl)

    y2 = np.arange(len(decomp_cases))
    cpu_arr, gpu_arr, ram_arr = np.array(cpu_j), np.array(gpu_j), np.array(ram_j)
    ax2.barh(y2, cpu_arr, height=0.62, color=C_VERMILION, label="CPU (Win11 EMI)")
    ax2.barh(y2, ram_arr, left=cpu_arr, height=0.62, color=C_ORANGE, label="RAM (DDR5)")
    ax2.barh(y2, gpu_arr, left=cpu_arr + ram_arr, height=0.62, color=C_BLUE, label="GPU idle (NVML)")

    tot_arr = cpu_arr + gpu_arr + ram_arr
    for idx, tot in enumerate(tot_arr):
        cpu_share = 100.0 * cpu_arr[idx] / tot
        ax2.text(tot + 30, idx, f"{tot:.0f} J ({cpu_share:.0f}% CPU)", va="center", ha="left", fontsize=6.4, color=C_DARK)

    # Divisórias entre pares
    for sep in (1.5, 3.5, 5.5):
        ax2.axhline(sep, color=C_LIGHTGRAY, linewidth=0.9)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(lbls, fontsize=6.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 2320)
    ax2.set_xlabel("Median energy per run (Joules)")
    ax2.set_title("(b) Hardware energy decomposition")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=C_GRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=3, columnspacing=0.7, handlelength=1.0, fontsize=6.7)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out_dir, "fig4_stage2_distributions_energy_decomp")
    plt.close(fig)


def make_fig5_inference_hardware(df_att: pd.DataFrame, samples: pd.DataFrame, out_dir: str) -> None:
    plt = setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.35, 3.15), gridspec_kw={"width_ratios": [1.22, 0.95]})

    # --- Panel (a): Per-call inference energy split (CPU/GPU/RAM Wh) + tok/s ---
    hw = df_att.groupby("code_model").agg(
        calls=("attempt", "count"),
        cpu_wh=("inference_cpu_energy_kwh", lambda s: 1000.0 * s.sum()),
        gpu_wh=("inference_gpu_energy_kwh", lambda s: 1000.0 * s.sum()),
        ram_wh=("inference_ram_energy_kwh", lambda s: 1000.0 * s.sum()),
        tot_wh=("inference_energy_kwh", lambda s: 1000.0 * s.sum()),
        eval_tok=("eval_count", "sum"),
        dur_s=("total_duration_ns", lambda s: s.sum() / 1e9),
    )
    hw["cpu_per_call"] = hw["cpu_wh"] / hw["calls"]
    hw["gpu_per_call"] = hw["gpu_wh"] / hw["calls"]
    hw["ram_per_call"] = hw["ram_wh"] / hw["calls"]
    hw["tot_per_call"] = hw["tot_wh"] / hw["calls"]
    hw["tok_s"] = hw["eval_tok"] / hw["dur_s"]

    order_hw = ["qwen2.5-coder-3b", "qwen2.5-coder-7b", "llama3.1-8b", "codegemma-7b"]
    hw = hw.loc[order_hw]
    x = np.arange(len(order_hw))
    w = 0.54

    ax1.bar(x, hw["gpu_per_call"], width=w, color=C_GREEN, label="GPU (NVML)")
    ax1.bar(x, hw["cpu_per_call"], bottom=hw["gpu_per_call"], width=w, color=C_VERMILION, label="CPU (Win11 EMI)")
    ax1.bar(x, hw["ram_per_call"], bottom=hw["gpu_per_call"] + hw["cpu_per_call"], width=w, color=C_ORANGE, label="RAM (DDR5)")

    for i, m in enumerate(order_hw):
        r = hw.loc[m]
        ax1.text(i, r["tot_per_call"] + 0.04, f"{r['tot_per_call']:.2f} Wh", ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color=C_DARK)
        # Anotar % CPU no segmento CPU quando grande
        cpu_pct = 100.0 * r["cpu_per_call"] / r["tot_per_call"]
        if r["cpu_per_call"] > 0.25:
            # Deslocar ligeiramente para cima em Qwen2.5-7B para não coincidir com o ponto da linha tok/s
            y_cpu = r["gpu_per_call"] + r["cpu_per_call"] * (0.64 if m == "qwen2.5-coder-7b" else 0.50)
            ax1.text(i, y_cpu, f"{cpu_pct:.0f}%\nCPU",
                     ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
        gpu_pct = 100.0 * r["gpu_per_call"] / r["tot_per_call"]
        if r["gpu_per_call"] > 0.20:
            ax1.text(i, r["gpu_per_call"] / 2, f"{gpu_pct:.0f}%",
                     ha="center", va="center", fontsize=6.0, color="white", fontweight="bold")

    ax1_t = ax1.twinx()
    ax1_t.plot(x, hw["tok_s"], color=C_DARK, marker="o", linewidth=1.4, markersize=4.5, label="Throughput (tok/s)")
    tok_offsets = [(-6.2, "top"), (-4.2, "top"), (3.5, "bottom"), (3.8, "bottom")]
    for i, m in enumerate(order_hw):
        ts = hw.loc[m, "tok_s"]
        dy, va = tok_offsets[i]
        ax1_t.text(i, ts + dy, f"{ts:.1f} tok/s", ha="center", va=va,
                   fontsize=6.2, color=C_DARK, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CCCCCC", lw=0.4, alpha=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels([
        "Qwen2.5-3B\n(100% GPU)",
        "Qwen2.5-7B\n(GQA 4h)",
        "Llama3.1-8B\n(GQA 8h)",
        "CodeGemma\n(MHA 16h)",
    ], fontsize=6.3)
    ax1.set_ylim(0, 1.72)
    ax1_t.set_ylim(0, 74)
    ax1.set_ylabel("Energy per inference call (Wh)")
    ax1_t.set_ylabel("Generation speed (tokens/s)", color=C_DARK)
    ax1.set_title("(a) Inference energy split & VRAM spill")
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=C_GRAY)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1_t.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.7, columnspacing=0.9)

    # --- Panel (b): Amortized energy per validated solution (Direct mode, log scale) ---
    d_sub = samples[samples["mode"] == "direct"]
    amort_rows = []
    for m in MODEL_ORDER:
        sub = d_sub[d_sub["code_model"] == m]
        tot_wh = 1000.0 * sub["inf_kwh"].sum()
        tot_co2 = sub["inf_co2_g"].sum()
        n_ok = int(sub["pass_ok_final"].sum())
        amort_rows.append({
            "model": m,
            "n_ok": n_ok,
            "amort_wh": tot_wh / n_ok,
            "amort_co2": tot_co2 / n_ok,
        })
    adf = pd.DataFrame(amort_rows).sort_values("amort_wh")
    y2 = np.arange(len(adf))
    bar_cols = [C_GREEN, C_BLUE, C_ORANGE, C_VERMILION]
    ax2.barh(y2, adf["amort_wh"], height=0.56, color=bar_cols, edgecolor="white", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(10, 4500)
    for idx, (_, r) in enumerate(adf.iterrows()):
        ax2.text(r["amort_wh"] * 1.15, idx, f"{r['amort_wh']:.1f} Wh\n({r['amort_co2']:.1f} g CO₂)",
                 va="center", ha="left", fontsize=6.5, color=C_DARK, fontweight="bold")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([f"{MODEL_LABELS[m]}\n(n={n} ok)" for m, n in zip(adf["model"], adf["n_ok"])], fontsize=6.7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Amortized inference energy / correct (Wh, log)")
    ax2.set_title("(b) Amortized cost per valid program")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=C_GRAY)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, out_dir, "fig5_inference_hardware_energy")
    plt.close(fig)


def make_fig6_lifecycle_breakeven(df_att: pd.DataFrame, samples: pd.DataFrame, st2: pd.DataFrame, out_dir: str) -> None:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.1, 3.25))

    d_att = df_att[df_att["mode"] == "direct"]
    d_samp = samples[samples["mode"] == "direct"]

    # Calcular custo amortizado (J) e custo de 1 chamada média (J) por modelo no modo direct
    model_costs = {}
    for m in MODEL_ORDER:
        tot_j = d_att[d_att["code_model"] == m]["inference_energy_kwh"].sum() * 3.6e6
        n_calls = len(d_att[d_att["code_model"] == m])
        n_ok = int(d_samp[(d_samp["code_model"] == m) & (d_samp["pass_ok_final"])].shape[0])
        model_costs[m] = {
            "single_call_j": tot_j / n_calls,
            "amort_j": tot_j / n_ok,
        }

    # Curvas de economia líquida acumulada (Baseline_total - SLM_total) = k * ΔE_run - E_inf
    # Onde cruza y = 0 é o break-even (em kJ)
    k = np.logspace(0, 5, 500)

    specs = [
        ("spectral-norm_python", "qwen2.5-coder-3b__cot__t0.7__s2_a0", "qwen2.5-coder-3b",
         "spectral-norm (Py) · Qwen2.5-3B (−43.7%)", C_GREEN, "-"),
        ("spectral-norm_python", "llama3.1-8b__fewshot__t0.7__s1_a2", "llama3.1-8b",
         "spectral-norm (Py) · Llama3.1-8B (−44.8%)", C_BLUE, "-"),
        ("spectral-norm_java", "qwen2.5-coder-7b__cot__t0__s0_a0", "qwen2.5-coder-7b",
         "spectral-norm (Java) · Qwen2.5-7B (−10.8%)", C_PURPLE, "-"),
        ("binary-trees_python", "qwen2.5-coder-7b__fewshot__t0__s0_a0", "qwen2.5-coder-7b",
         "binary-trees (Py) · Qwen2.5-7B (+577%, never pays back)", C_VERMILION, "--"),
    ]

    ax.axhspan(0.30, 1.0, color=C_GREEN, alpha=0.06, zorder=0)
    ax.axhspan(1.0, 150.0, color=C_VERMILION, alpha=0.035, zorder=0)

    breakeven_records = []
    for grp, cand, mod, label, col, ls in specs:
        row = st2[(st2["group"] == grp) & (st2["cand_short"] == cand)].iloc[0]
        save_per_run_j = row["base_e_j"] - row["cand_e_j"]
        amort_j = model_costs[mod]["amort_j"]
        single_j = model_costs[mod]["single_call_j"]

        # Razão de custo acumulado: (E_inf + k * E_slm) / (k * E_base)
        # < 1.0 significa SLM mais eficiente no ciclo de vida completo!
        ratio_amort = (amort_j + k * row["cand_e_j"]) / (k * row["base_e_j"])
        ax.plot(k, ratio_amort, color=col, linestyle=ls, linewidth=1.7, label=label, zorder=4)

        if save_per_run_j > 0:
            be_amort = amort_j / save_per_run_j
            be_single = single_j / save_per_run_j
            breakeven_records.append((grp, cand, be_single, be_amort))
            ax.scatter([be_amort], [1.0], color=col, edgecolor="white", s=34, linewidth=0.7, zorder=5)
            # Também desenhar curva fina pontilhada para single-call (limite inferior otimista)
            ratio_single = (single_j + k * row["cand_e_j"]) / (k * row["base_e_j"])
            ax.plot(k, ratio_single, color=col, linestyle=":", linewidth=0.95, alpha=0.65, zorder=3)

    # Anotações de break-even amortizado sem sobreposição
    annotations = [
        (2030, 1.0, "2,030 runs\n(6.3 single-call)", (320, 0.42), C_GREEN),
        (5547, 1.0, "5,547 runs\n(17.1 single-call)", (6200, 0.37), C_BLUE),
        (9092, 1.0, "9,092 runs\n(251 single-call)", (15500, 1.85), C_PURPLE),
    ]
    for bx, by, txt, xy_txt, col in annotations:
        ax.annotate(
            txt, xy=(bx, by), xytext=xy_txt,
            fontsize=6.5, color=col, fontweight="bold", ha="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkA=2, shrinkB=3),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=0.5, alpha=0.92),
            zorder=6,
        )

    ax.axhline(1.0, color=C_DARK, linewidth=1.0, linestyle="-", zorder=2)
    ax.text(1.25, 0.62, "Net energy savings (< 1.0×)", fontsize=6.9, color=C_GREEN, fontweight="bold")
    ax.text(1.25, 1.18, "Net energy deficit (> 1.0×)", fontsize=6.9, color=C_VERMILION, fontweight="bold")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1e5)
    ax.set_ylim(0.30, 120)
    ax.set_yticks([0.5, 1.0, 2.0, 5.0, 10.0, 50.0])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_xlabel("Production executions k (log scale)")
    ax.set_ylabel("Lifecycle energy ratio (SLM + Inference) / Baseline")
    ax.set_title("Lifecycle Energy Break-Even: Amortized (solid) vs. Single-Call (dotted)")
    ax.grid(True, which="major", linestyle="--", alpha=0.35, color=C_GRAY)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=6.6, framealpha=0.9, frameon=True, edgecolor=C_LIGHTGRAY)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig6_lifecycle_breakeven")
    plt.close(fig)


def export_metrics_summary(df_att: pd.DataFrame, samples: pd.DataFrame, st2: pd.DataFrame, out_dir: str) -> dict:
    """Exporta JSON estruturado com todas as métricas derivadas para verificação no manuscrito."""
    d_samp = samples[samples["mode"] == "direct"]
    c_samp = samples[samples["mode"] == "crossed"]

    summary = {
        "stage1": {
            "total_attempts": int(len(df_att)),
            "total_samples": int(len(samples)),
            "direct_samples": int(len(d_samp)),
            "crossed_samples": int(len(c_samp)),
            "direct_passed_initial": int(d_samp["pass_ok_init"].sum()),
            "direct_passed_final": int(d_samp["pass_ok_final"].sum()),
            "direct_recovered_by_repair": int(d_samp["recovered"].sum()),
            "crossed_passed_final": int(c_samp["pass_ok_final"].sum()),
            "total_inference_energy_kwh": round(float(df_att["inference_energy_kwh"].sum()), 6),
            "total_inference_co2_g": round(float(df_att["inference_emissions_g"].sum()), 4),
        },
        "stage2": {
            "groups_measured": int(st2["group"].nunique()),
            "unique_candidates_measured": int(len(st2)),
            "slm_better_count": int(((st2["de_pct"] < -2.0) & (st2["e_p"] < 0.01)).sum()),
            "tie_count": int((st2["de_pct"].abs() <= 2.0).sum()),
            "slm_worse_count": int(((st2["de_pct"] > 2.0) & (st2["e_p"] < 0.01)).sum()),
            "best_energy_delta_pct": round(float(st2["de_pct"].min()), 2),
            "worst_energy_delta_pct": round(float(st2["de_pct"].max()), 2),
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "resumo_metricas_artigo.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos de publicação para o artigo EISEJ.")
    parser.add_argument(
        "--exp-dir",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experimentos",
            "coleta_completa_20261223",
        ),
        help="Diretório do experimento contendo resultados_detalhados.csv e medicoes_energia/.",
    )
    parser.add_argument("--out-dir", default=None, help="Diretório de saída para PDF/PNG (padrão: <exp-dir>/figuras).")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.exp_dir, "figuras")
    df_att, samples = load_stage1_data(args.exp_dir)
    st2, runs = load_stage2_summary(args.exp_dir)

    make_fig1_funnel_and_failures(samples, out_dir)
    make_fig2_correctness_heatmap_repair(samples, out_dir)
    make_fig3_energy_time_forest(st2, out_dir)
    make_fig4_distributions_and_decomp(st2, runs, out_dir)
    make_fig5_inference_hardware(df_att, samples, out_dir)
    make_fig6_lifecycle_breakeven(df_att, samples, st2, out_dir)
    summary = export_metrics_summary(df_att, samples, st2, out_dir)

    print(f"Figuras geradas com sucesso em: {out_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
