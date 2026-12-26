#!/usr/bin/env python3
"""
Análise estatística não paramétrica e decomposição energética (Itens 10 e 11)
para comparações entre implementações geradas por SLM e baselines humanos CLBG.

Calcula, sem dependências externas (apenas biblioteca padrão do Python):
- Mediana, IQR (Q3 - Q1), média, desvio-padrão e diferença relativa (%);
- Teste de Mann-Whitney U bilateral (com correção de empates e continuidade);
- Tamanho de efeito: Cliff's delta (com classificação de Romano et al., 2006)
  e Vargha-Delaney A12;
- Intervalo de confiança 95% por bootstrap (com seed fixo) para diferença de
  medianas e diferença percentual relativa;
- Decomposição energética CPU / GPU / RAM (% do total);
- Exportação para CSV e tabela LaTeX (`booktabs`) pronta para o artigo.

Exemplos:
  # Comparando dois CSVs do CodeCarbon já coletados:
  python3 scripts/analise_estatistica.py \\
    --baseline-csv resultados/pidigits_baseline_clbg_python/emissoes_pidigits.csv \\
    --candidate-csv resultados/pidigits_codegemma-7b_cot_0_python/emissoes_pidigits.csv \\
    --baseline-label "CLBG reference" --candidate-label "codegemma:7b"

  # Comparando diretamente um CSV gerado por medir_energia_intercalado.py:
  python3 scripts/analise_estatistica.py \\
    --interleaved-csv resultados/pidigits_intercalado/medicoes_intercaladas_pidigits.csv \\
    --baseline-name baseline --candidate-name codegemma-7b
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any

METRICS_SPEC = [
    ("duration", "Execution time (s)", 1.0),
    ("energy_consumed", "Total energy (kWh)", 1.0),
    ("cpu_energy", "CPU energy (kWh)", 1.0),
    ("gpu_energy", "GPU energy (kWh)", 1.0),
    ("ram_energy", "RAM energy (kWh)", 1.0),
    ("emissions", "CO2 emissions (g)", 1000.0),
    ("emissions_rate", "CO2 rate (g/s)", 1000.0),
]


@dataclass
class MetricComparison:
    metric_col: str
    metric_label: str
    n_baseline: int
    n_candidate: int
    baseline_median: float
    baseline_iqr: float
    baseline_mean: float
    baseline_sd: float
    candidate_median: float
    candidate_iqr: float
    candidate_mean: float
    candidate_sd: float
    diff_median_pct: float
    diff_mean_pct: float
    ci95_diff_median_low: float
    ci95_diff_median_high: float
    mann_whitney_u: float
    mann_whitney_z: float
    p_value: float
    cliffs_delta: float
    cliffs_magnitude: str
    vargha_delaney_a12: float


def percentile(sorted_vals: list[float], p: float) -> float:
    """Percentil linear (método R-7 / NumPy padrão) para lista já ordenada."""
    if not sorted_vals:
        raise ValueError("Lista vazia para cálculo de percentil.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def median_and_iqr(values: list[float]) -> tuple[float, float]:
    s = sorted(values)
    q1 = percentile(s, 25.0)
    med = percentile(s, 50.0)
    q3 = percentile(s, 75.0)
    return med, q3 - q1


def mann_whitney_u(x: list[float], y: list[float]) -> tuple[float, float, float]:
    """
    Teste U de Mann-Whitney bilateral (aproximação normal com correção de
    empates e correção de continuidade).

    Retorna (U_x, z, p_value).
    """
    nx, ny = len(x), len(y)
    if nx < 1 or ny < 1:
        raise ValueError("Amostras x e y devem ter pelo menos 1 elemento.")

    # Ordenação combinada com postos médios para empates
    tagged = [(v, 0) for v in x] + [(v, 1) for v in y]
    tagged.sort(key=lambda pair: pair[0])

    n_tot = nx + ny
    ranks_x = 0.0
    tie_counts: list[int] = []
    i = 0
    while i < n_tot:
        j = i
        while j + 1 < n_tot and tagged[j + 1][0] == tagged[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        group_size = j - i + 1
        if group_size > 1:
            tie_counts.append(group_size)
        for k in range(i, j + 1):
            if tagged[k][1] == 0:
                ranks_x += avg_rank
        i = j + 1

    u_x = ranks_x - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0

    # Variância corrigida para empates
    tie_term = sum(t**3 - t for t in tie_counts)
    denom = n_tot * (n_tot - 1)
    var_u = (
        (nx * ny / 12.0) * ((n_tot + 1) - (tie_term / denom))
        if denom > 0
        else 0.0
    )

    if var_u <= 0.0:
        return u_x, 0.0, 1.0

    diff = abs(u_x - mu)
    # Correção de continuidade
    z_abs = max(0.0, diff - 0.5) / math.sqrt(var_u)
    z = z_abs if u_x >= mu else -z_abs
    p_val = math.erfc(z_abs / math.sqrt(2.0))
    return u_x, z, min(1.0, max(0.0, p_val))


def cliffs_delta(x: list[float], y: list[float]) -> tuple[float, str]:
    """
    Calcula Cliff's delta entre x (candidato) e y (baseline):
        delta = (#(x_i > y_j) - #(x_i < y_j)) / (n_x * n_y)
    Interpretação de magnitude segundo Romano et al. (2006).
    """
    nx, ny = len(x), len(y)
    if nx < 1 or ny < 1:
        raise ValueError("Amostras x e y devem ter pelo menos 1 elemento.")

    gt = 0
    lt = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                gt += 1
            elif xi < yj:
                lt += 1

    delta = (gt - lt) / (nx * ny)
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def vargha_delaney_a12(x: list[float], y: list[float]) -> float:
    """Calcula Vargha-Delaney A12 = P(x > y) + 0.5 * P(x == y)."""
    nx, ny = len(x), len(y)
    if nx < 1 or ny < 1:
        raise ValueError("Amostras x e y devem ter pelo menos 1 elemento.")
    score = 0.0
    for xi in x:
        for yj in y:
            if xi > yj:
                score += 1.0
            elif xi == yj:
                score += 0.5
    return score / (nx * ny)


def bootstrap_ci_median_diff(
    candidate: list[float],
    baseline: list[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """IC (1 - alpha) por bootstrap percentil para median(candidate) - median(baseline)."""
    rng = random.Random(seed)
    nc, nb = len(candidate), len(baseline)
    diffs: list[float] = []
    for _ in range(n_boot):
        sc = sorted(candidate[rng.randrange(nc)] for _ in range(nc))
        sb = sorted(baseline[rng.randrange(nb)] for _ in range(nb))
        diffs.append(percentile(sc, 50.0) - percentile(sb, 50.0))
    diffs.sort()
    low = percentile(diffs, 100.0 * (alpha / 2.0))
    high = percentile(diffs, 100.0 * (1.0 - alpha / 2.0))
    return low, high


def _load_csv_rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compare_datasets(
    baseline_rows: list[dict[str, str]],
    candidate_rows: list[dict[str, str]],
    n_boot: int = 2000,
    seed: int = 42,
) -> list[MetricComparison]:
    results: list[MetricComparison] = []
    for col, label, scale in METRICS_SPEC:
        b_vals = [float(r[col]) * scale for r in baseline_rows if r.get(col) not in ("", None)]
        c_vals = [float(r[col]) * scale for r in candidate_rows if r.get(col) not in ("", None)]
        if not b_vals or not c_vals:
            continue

        b_med, b_iqr = median_and_iqr(b_vals)
        c_med, c_iqr = median_and_iqr(c_vals)
        b_mean = statistics.mean(b_vals)
        c_mean = statistics.mean(c_vals)
        b_sd = statistics.stdev(b_vals) if len(b_vals) > 1 else 0.0
        c_sd = statistics.stdev(c_vals) if len(c_vals) > 1 else 0.0

        diff_med_pct = ((c_med - b_med) / b_med * 100.0) if b_med != 0 else 0.0
        diff_mean_pct = ((c_mean - b_mean) / b_mean * 100.0) if b_mean != 0 else 0.0
        ci_lo, ci_hi = bootstrap_ci_median_diff(c_vals, b_vals, n_boot=n_boot, seed=seed)
        u_stat, z_stat, p_val = mann_whitney_u(c_vals, b_vals)
        delta, mag = cliffs_delta(c_vals, b_vals)
        a12 = vargha_delaney_a12(c_vals, b_vals)

        results.append(
            MetricComparison(
                metric_col=col,
                metric_label=label,
                n_baseline=len(b_vals),
                n_candidate=len(c_vals),
                baseline_median=b_med,
                baseline_iqr=b_iqr,
                baseline_mean=b_mean,
                baseline_sd=b_sd,
                candidate_median=c_med,
                candidate_iqr=c_iqr,
                candidate_mean=c_mean,
                candidate_sd=c_sd,
                diff_median_pct=diff_med_pct,
                diff_mean_pct=diff_mean_pct,
                ci95_diff_median_low=ci_lo,
                ci95_diff_median_high=ci_hi,
                mann_whitney_u=u_stat,
                mann_whitney_z=z_stat,
                p_value=p_val,
                cliffs_delta=delta,
                cliffs_magnitude=mag,
                vargha_delaney_a12=a12,
            )
        )
    return results


def compute_energy_shares(rows: list[dict[str, str]]) -> dict[str, float]:
    """Calcula a participação percentual de CPU, GPU e RAM na energia total."""
    cpu = sum(float(r["cpu_energy"]) for r in rows if r.get("cpu_energy") not in ("", None))
    gpu = sum(float(r["gpu_energy"]) for r in rows if r.get("gpu_energy") not in ("", None))
    ram = sum(float(r["ram_energy"]) for r in rows if r.get("ram_energy") not in ("", None))
    total = sum(float(r["energy_consumed"]) for r in rows if r.get("energy_consumed") not in ("", None))
    denom = total if total > 0 else (cpu + gpu + ram)
    if denom <= 0:
        return {"cpu_pct": 0.0, "gpu_pct": 0.0, "ram_pct": 0.0}
    return {
        "cpu_pct": round(100.0 * cpu / denom, 2),
        "gpu_pct": round(100.0 * gpu / denom, 2),
        "ram_pct": round(100.0 * ram / denom, 2),
    }


def _fmt_num(val: float) -> str:
    if val == 0:
        return "0"
    av = abs(val)
    if av < 1e-2 or av >= 1e4:
        return f"{val:.3e}"
    return f"{val:.4f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _escape_latex(text: str) -> str:
    """Escapa caracteres especiais LaTeX em rótulos e legendas de tabelas."""
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def render_latex_table(
    comparisons: list[MetricComparison],
    baseline_label: str,
    candidate_label: str,
    caption: str = "Statistical comparison between baseline and SLM implementation",
    label: str = "tab:stats-comparison",
) -> str:
    safe_caption = _escape_latex(caption)
    safe_base = _escape_latex(baseline_label)
    safe_cand = _escape_latex(candidate_label)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{safe_caption}}}",
        f"\\label{{{label}}}",
        r"\footnotesize",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        (
            f"\\textbf{{Metric}} & \\textbf{{{safe_base} (Med/IQR)}} & "
            f"\\textbf{{{safe_cand} (Med/IQR)}} & \\textbf{{$\\Delta$ Med}} & "
            r"\textbf{$p$-value} & \textbf{Cliff's $\delta$} & \textbf{$\hat{A}_{12}$} \\"
        ),
        r"\midrule",
    ]
    for c in comparisons:
        sign = "+" if c.diff_median_pct >= 0 else ""
        lines.append(
            f"{c.metric_label} & "
            f"{_fmt_num(c.baseline_median)} ({_fmt_num(c.baseline_iqr)}) & "
            f"{_fmt_num(c.candidate_median)} ({_fmt_num(c.candidate_iqr)}) & "
            f"{sign}{c.diff_median_pct:.1f}\\% & "
            f"{_fmt_p(c.p_value)} & "
            f"{c.cliffs_delta:+.3f} ({c.cliffs_magnitude}) & "
            f"{c.vargha_delaney_a12:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def comparison_to_dict(c: MetricComparison) -> dict[str, Any]:
    return {
        "metric_col": c.metric_col,
        "metric_label": c.metric_label,
        "n_baseline": c.n_baseline,
        "n_candidate": c.n_candidate,
        "baseline_median": c.baseline_median,
        "baseline_iqr": c.baseline_iqr,
        "baseline_mean": c.baseline_mean,
        "baseline_sd": c.baseline_sd,
        "candidate_median": c.candidate_median,
        "candidate_iqr": c.candidate_iqr,
        "candidate_mean": c.candidate_mean,
        "candidate_sd": c.candidate_sd,
        "diff_median_pct": round(c.diff_median_pct, 4),
        "diff_mean_pct": round(c.diff_mean_pct, 4),
        "ci95_diff_median_low": c.ci95_diff_median_low,
        "ci95_diff_median_high": c.ci95_diff_median_high,
        "mann_whitney_u": round(c.mann_whitney_u, 4),
        "mann_whitney_z": round(c.mann_whitney_z, 4),
        "p_value": c.p_value,
        "cliffs_delta": round(c.cliffs_delta, 4),
        "cliffs_magnitude": c.cliffs_magnitude,
        "vargha_delaney_a12": round(c.vargha_delaney_a12, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-csv", help="CSV de emissões do baseline")
    parser.add_argument("--candidate-csv", help="CSV de emissões da implementação SLM")
    parser.add_argument("--interleaved-csv", help="CSV unificado gerado por medir_energia_intercalado.py")
    parser.add_argument("--baseline-name", help="Valor da coluna 'candidate' para o baseline (com --interleaved-csv)")
    parser.add_argument("--candidate-name", help="Valor da coluna 'candidate' para o SLM (com --interleaved-csv)")
    parser.add_argument("--baseline-label", default="CLBG reference")
    parser.add_argument("--candidate-label", default="SLM")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv-out", help="Arquivo CSV para salvar a tabela estatística")
    parser.add_argument("--latex-out", help="Arquivo .tex para salvar a tabela LaTeX (booktabs)")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.interleaved_csv:
        if not (args.baseline_name and args.candidate_name):
            parser.error("--interleaved-csv exige --baseline-name e --candidate-name")
        all_rows = _load_csv_rows(args.interleaved_csv)
        base_rows = [r for r in all_rows if r.get("candidate") == args.baseline_name]
        cand_rows = [r for r in all_rows if r.get("candidate") == args.candidate_name]
    elif args.baseline_csv and args.candidate_csv:
        base_rows = _load_csv_rows(args.baseline_csv)
        cand_rows = _load_csv_rows(args.candidate_csv)
    else:
        parser.error("Informe (--baseline-csv e --candidate-csv) ou --interleaved-csv.")
        return 2

    if not base_rows or not cand_rows:
        print("ERRO: uma das amostras está vazia após o filtro.", file=sys.stderr)
        return 1

    comparisons = compare_datasets(base_rows, cand_rows, n_boot=args.n_boot, seed=args.seed)
    base_shares = compute_energy_shares(base_rows)
    cand_shares = compute_energy_shares(cand_rows)

    print(f"=== Análise Estatística: {args.candidate_label} vs {args.baseline_label} ===")
    print(f"Amostras: baseline n={len(base_rows)}, candidato n={len(cand_rows)}")
    print(
        f"Decomposição {args.baseline_label}: CPU={base_shares['cpu_pct']}% | "
        f"GPU={base_shares['gpu_pct']}% | RAM={base_shares['ram_pct']}%"
    )
    print(
        f"Decomposição {args.candidate_label}: CPU={cand_shares['cpu_pct']}% | "
        f"GPU={cand_shares['gpu_pct']}% | RAM={cand_shares['ram_pct']}%\n"
    )
    for c in comparisons:
        sign = "+" if c.diff_median_pct >= 0 else ""
        print(
            f"  {c.metric_label:20s} | base med={_fmt_num(c.baseline_median)} (IQR {_fmt_num(c.baseline_iqr)}) | "
            f"cand med={_fmt_num(c.candidate_median)} (IQR {_fmt_num(c.candidate_iqr)}) | "
            f"delta={sign}{c.diff_median_pct:.1f}% | p={_fmt_p(c.p_value)} | "
            f"Cliff's d={c.cliffs_delta:+.3f} ({c.cliffs_magnitude}) | A12={c.vargha_delaney_a12:.3f}"
        )

    if args.csv_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv_out)), exist_ok=True)
        rows_out = [comparison_to_dict(c) for c in comparisons]
        with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)

    if args.latex_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.latex_out)), exist_ok=True)
        tex = render_latex_table(
            comparisons,
            baseline_label=args.baseline_label,
            candidate_label=args.candidate_label,
        )
        with open(args.latex_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(tex)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
