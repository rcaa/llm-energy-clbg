"""
Gera um resumo tabular (Rodada 1, Rodada 2, ..., Total, Média) a partir
do CSV bruto de emissões do CodeCarbon acumulado por um dos scripts
medir_*.py, incluindo decomposição energética CPU / GPU / RAM (Item 10).

Total (TE / TEC / CPU / GPU / RAM / TCO2) = soma das rodadas.
Média (ME / CO2eq/s) = média das rodadas.

Uso:
  python3 ollama/scripts/metricas-codigo/resumo_medicoes.py <nome-da-pasta-do-combo>
  ex: python3 ollama/scripts/metricas-codigo/resumo_medicoes.py pidigits_baseline_clbg_python

Lê ollama/resultados/<combo>/emissoes_<problema>.csv e escreve
ollama/resultados/<combo>/resumo_<problema>.csv ao lado.
"""
import csv
import os
import statistics
import sys


def _float(row: dict, key: str) -> float:
    val = row.get(key, "")
    return float(val) if val not in ("", None) else 0.0


def gerar_resumo_csv(csv_path: str) -> tuple[str, list[dict]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    if not all_rows:
        raise ValueError(f"CSV vazio: {csv_path}")

    projetos = list(dict.fromkeys(r["project_name"] for r in all_rows))
    projeto_alvo = projetos[-1]
    if len(projetos) > 1:
        print(f"AVISO: {len(projetos)} project_name diferentes; usando só '{projeto_alvo}'.")
        rows = [r for r in all_rows if r["project_name"] == projeto_alvo]
    else:
        rows = all_rows

    rows.sort(key=lambda r: r.get("timestamp", ""))

    tabela: list[dict] = []
    for idx, r in enumerate(rows, start=1):
        tabela.append({
            "Rodada": idx,
            "Duração (s)": _float(r, "duration"),
            "Energia (kWh)": _float(r, "energy_consumed"),
            "CPU (kWh)": _float(r, "cpu_energy"),
            "GPU (kWh)": _float(r, "gpu_energy"),
            "RAM (kWh)": _float(r, "ram_energy"),
            "CO2 (g)": _float(r, "emissions") * 1000.0,
            "CO2eq/s (g/s)": _float(r, "emissions_rate") * 1000.0,
        })

    def _sum(col: str) -> float:
        return sum(item[col] for item in tabela)

    def _mean(col: str) -> float:
        return statistics.mean(item[col] for item in tabela)

    total_row = {
        "Rodada": "Total (TE / TEC / TCO2)",
        "Duração (s)": _sum("Duração (s)"),
        "Energia (kWh)": _sum("Energia (kWh)"),
        "CPU (kWh)": _sum("CPU (kWh)"),
        "GPU (kWh)": _sum("GPU (kWh)"),
        "RAM (kWh)": _sum("RAM (kWh)"),
        "CO2 (g)": _sum("CO2 (g)"),
        "CO2eq/s (g/s)": "",
    }
    media_row = {
        "Rodada": "Média (ME)",
        "Duração (s)": _mean("Duração (s)"),
        "Energia (kWh)": _mean("Energia (kWh)"),
        "CPU (kWh)": _mean("CPU (kWh)"),
        "GPU (kWh)": _mean("GPU (kWh)"),
        "RAM (kWh)": _mean("RAM (kWh)"),
        "CO2 (g)": _mean("CO2 (g)"),
        "CO2eq/s (g/s)": _mean("CO2eq/s (g/s)"),
    }
    return projeto_alvo, [*tabela, total_row, media_row]


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    combo = sys.argv[1]
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # ollama/
    resultados_dir = os.path.join(base_dir, "resultados", combo)

    if not os.path.isdir(resultados_dir):
        print(f"ERRO: pasta não encontrada: {resultados_dir}")
        sys.exit(1)

    candidatos = [f for f in os.listdir(resultados_dir) if f.startswith("emissoes_") and f.endswith(".csv")]
    if len(candidatos) != 1:
        print(f"ERRO: esperava 1 arquivo emissoes_*.csv em {resultados_dir}, achei {len(candidatos)}: {candidatos}")
        sys.exit(1)

    csv_path = os.path.join(resultados_dir, candidatos[0])
    projeto, resultado = gerar_resumo_csv(csv_path)

    total = resultado[-2]
    tec = total["Energia (kWh)"] or 1.0
    print(f"=== {projeto} ({len(resultado) - 2} rodadas) ===")
    print(
        f"  TE: {total['Duração (s)']:.3f} s | TEC: {total['Energia (kWh)']:.6e} kWh | "
        f"TCO2: {total['CO2 (g)']:.4f} g"
    )
    print(
        f"  Decomposição: CPU={100*total['CPU (kWh)']/tec:.1f}% | "
        f"GPU={100*total['GPU (kWh)']/tec:.1f}% | "
        f"RAM={100*total['RAM (kWh)']/tec:.1f}%"
    )

    saida = os.path.join(resultados_dir, f"resumo_{candidatos[0].split('emissoes_', 1)[1]}")
    with open(saida, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultado[0].keys()))
        writer.writeheader()
        writer.writerows(resultado)
    print(f"\nResumo salvo em: {os.path.relpath(saida, base_dir)}")


if __name__ == "__main__":
    main()
