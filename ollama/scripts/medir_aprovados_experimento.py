#!/usr/bin/env python3
"""
Orquestrador automático de medição de energia intercalada + análise estatística
para todas as implementações aprovadas (diff_correto == 'sim') geradas por
`executar_experimento.py`.

Para cada par (problema, linguagem) com ao menos uma implementação aprovada:
1. Seleciona a primeira amostra/tentativa aprovada de cada combinação única
   (mode, prompt_source, code_model, estrategia, temperatura).
2. Valida individualmente cada candidato por SHA-256 em streaming no próprio N
   de desempenho oficial CLBG contra o baseline humano oficial em
   `ollama/baselines-clbg/<problema>/<problema>.<ext>`.
   Candidatos que divergem ou excedem timeout no N de desempenho são registrados
   em `falhas_perf_verificacao.json` sem impedir a medição dos demais.
3. Executa `medir_energia_intercalado.run_interleaved_measurement(...)` com o
   protocolo intercalado completo (padrão: 3 lotes x 10 rodadas, warmup=1,
   cooldown=2s, batch_cooldown=10s).
4. Executa `analise_estatistica.py` (Mann-Whitney U, Cliff's delta, A12, IC
   bootstrap + tabela LaTeX) para cada candidato contra o baseline humano.

Uso:
  python3 scripts/medir_aprovados_experimento.py --exp-dir ollama/experimentos/run_full
  python3 scripts/medir_aprovados_experimento.py --exp-dir ollama/experimentos/run_full --dry-run
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import analise_estatistica as ae
import medir_energia_intercalado as mei
import validar_codigo as vc

# Valores de N calibrados para Python puro (CPython single-thread) nos problemas
# em que o N oficial CLBG (dimensionado para C++/Java compilados) excede minutos
# ou o timeout de 300s por rodada. Usado de forma idêntica para baseline e SLM
# dentro do mesmo grupo, e registrado explicitamente no resumo JSON.
# pidigits permanece no N=10000 oficial pois usa inteiros nativos em C (~2s/rodada).
PYTHON_CALIBRATED_PERF_N: dict[str, str] = {
    "binary-trees": "18",
    "fannkuch-redux": "10",
    "fasta": "5000000",
    "mandelbrot": "4000",
    "spectral-norm": "1500",
}


def resolve_perf_n(
    problema: str,
    linguagem: str,
    calibrate_python_n: bool = True,
    perf_n_overrides: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Retorna (perf_n, origem) para o par (problema, linguagem)."""
    if perf_n_overrides and problema in perf_n_overrides:
        return str(perf_n_overrides[problema]), "override"
    if (
        calibrate_python_n
        and linguagem.strip().lower() in ("python", "py")
        and problema in PYTHON_CALIBRATED_PERF_N
    ):
        return PYTHON_CALIBRATED_PERF_N[problema], "python_calibrated"
    return mei.DEFAULT_PERF_N[problema], "official_clbg"


def _unload_ollama_models(ollama_host: str = "http://localhost:11434") -> list[str]:
    """Descarrega modelos residentes na VRAM do Ollama (keep_alive=0) antes das medições de energia."""
    unloaded: list[str] = []
    base = ollama_host.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/ps", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name") for m in data.get("models", []) if m.get("name")]
        for name in models:
            body = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{base}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5):
                pass
            unloaded.append(name)
    except Exception:
        pass
    return unloaded


def _sanitize_name(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")


def _resolve_code_path(exp_dir: str, row: dict[str, str]) -> str:
    rel = (row.get("code_path") or "").strip()
    if rel:
        candidate = os.path.join(exp_dir, rel)
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    # Fallback determinístico pelo layout padrão de executar_experimento.py
    ext = vc.LANG_TO_EXT[row["linguagem"]]
    fallback = os.path.join(
        exp_dir,
        "artifacts",
        row["mode"],
        row["problema"],
        row["prompt_source"],
        row["code_model"],
        row["estrategia"],
        f"temp_{row['temperatura']}",
        row["linguagem"],
        f"sample_{row['sample']}",
        f"attempt_{row['attempt']}",
        f"{row['problema']}.{ext}",
    )
    return os.path.abspath(fallback)


def select_approved_candidates(exp_dir: str) -> dict[tuple[str, str], list[mei.CandidateImpl]]:
    """
    Lê `resultados_detalhados.csv` e seleciona 1 implementação aprovada por
    combinação única (mode, prompt_source, code_model, estrategia, temperatura),
    agrupada por (problema, linguagem).
    """
    csv_path = os.path.join(exp_dir, "resultados_detalhados.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {csv_path}")

    seen_combos: set[tuple[str, ...]] = set()
    grouped: dict[tuple[str, str], list[mei.CandidateImpl]] = defaultdict(list)

    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("diff_correto") != "sim":
                continue
            combo_key = (
                row["mode"],
                row["problema"],
                row["prompt_source"],
                row["code_model"],
                row["estrategia"],
                row["temperatura"],
                row["linguagem"],
            )
            if combo_key in seen_combos:
                continue
            code_path = _resolve_code_path(exp_dir, row)
            if not os.path.isfile(code_path):
                continue
            seen_combos.add(combo_key)
            ext = vc.LANG_TO_EXT[row["linguagem"]]
            cand_name = _sanitize_name(
                f"{row['mode']}__{row['prompt_source']}__{row['code_model']}__"
                f"{row['estrategia']}__t{row['temperatura']}__s{row['sample']}_a{row['attempt']}"
            )
            grouped[(row["problema"], row["linguagem"])].append(
                mei.CandidateImpl(name=cand_name, src_path=code_path, ext=ext)
            )

    return dict(sorted(grouped.items()))


def _save_summary(dest_root: str, summary: dict[str, Any]) -> None:
    with open(os.path.join(dest_root, "resumo_medicoes_aprovados.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")


def run_measurements_for_experiment(
    exp_dir: str,
    out_root: str | None = None,
    batches: int = 3,
    runs_per_batch: int = 10,
    order: str = "alternate",
    seed: int = 42,
    warmup: int = 1,
    cooldown: float = 2.0,
    batch_cooldown: float = 10.0,
    country: str = "BRA",
    verify_timeout: float = 300.0,
    resume: bool = True,
    calibrate_python_n: bool = True,
    unload_ollama: bool = True,
    perf_n_overrides: dict[str, str] | None = None,
    tracker_factory=None,
    telemetry_fn=None,
    sleep_fn=None,
) -> dict[str, Any]:
    """Executa medições intercaladas e estatística para todos os grupos (problema, linguagem) aprovados."""
    grouped = select_approved_candidates(exp_dir)
    dest_root = out_root or os.path.join(exp_dir, "medicoes_energia")
    os.makedirs(dest_root, exist_ok=True)

    selection_snapshot = {
        f"{prob}/{lang}": {
            "perf_n": resolve_perf_n(prob, lang, calibrate_python_n, perf_n_overrides)[0],
            "perf_n_source": resolve_perf_n(prob, lang, calibrate_python_n, perf_n_overrides)[1],
            "candidates": [{"name": c.name, "src_path": c.src_path} for c in cands],
        }
        for (prob, lang), cands in grouped.items()
    }
    with open(os.path.join(dest_root, "candidatos_selecionados.json"), "w", encoding="utf-8") as f:
        json.dump(selection_snapshot, f, indent=2, ensure_ascii=False)
        f.write("\n")

    if unload_ollama and tracker_factory is None:
        unloaded = _unload_ollama_models(os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        if unloaded:
            print(f"[ISOLAMENTO] Modelos Ollama descarregados da VRAM: {unloaded}; aguardando 5s...", flush=True)
            (sleep_fn or time.sleep)(5.0)

    summary: dict[str, Any] = {
        "exp_dir": os.path.abspath(exp_dir),
        "out_root": os.path.abspath(dest_root),
        "calibrate_python_n": calibrate_python_n,
        "groups_total": len(grouped),
        "groups_measured": [],
        "groups_skipped_resume": [],
        "perf_verification_failures": [],
        "group_errors": [],
    }
    _save_summary(dest_root, summary)

    for (prob, lang), cands in grouped.items():
        group_dir = os.path.join(dest_root, f"{prob}_{lang}")
        interleaved_csv = os.path.join(group_dir, f"medicoes_intercaladas_{prob}.csv")
        if resume and os.path.isfile(interleaved_csv):
            print(f"[RESUME] Pulando {prob}/{lang} (já medido em {interleaved_csv})", flush=True)
            summary["groups_skipped_resume"].append(f"{prob}/{lang}")
            _save_summary(dest_root, summary)
            continue

        os.makedirs(group_dir, exist_ok=True)
        perf_n, perf_n_source = resolve_perf_n(
            prob, lang, calibrate_python_n=calibrate_python_n, perf_n_overrides=perf_n_overrides
        )
        base_path = vc.get_baseline_path(prob, lang)
        base_impl = mei.CandidateImpl(
            name="baseline",
            src_path=os.path.abspath(base_path),
            ext=vc.LANG_TO_EXT[lang],
        )

        # Verifica individualmente baseline e cada candidato no N de desempenho.
        # Qualquer erro ou timeout no baseline ou em um candidato é isolado e
        # registrado sem abortar a medição dos demais grupos.
        valid_cands: list[mei.CandidateImpl] = []
        with tempfile.TemporaryDirectory(prefix=f"precheck_{prob}_") as tmp_build:
            binary = vc.VALIDACAO[prob]["tool"] == "cmp"
            try:
                base_cmd = mei.prepare_run_command(base_impl, prob, os.path.join(tmp_build, "base"))
                ref_info = mei.compute_command_output_sha256(
                    base_cmd, perf_n, binary=binary, timeout=verify_timeout
                )
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(
                    f"[ERRO BASELINE] {prob}/{lang} (N={perf_n}, {perf_n_source}): {msg} — pulando grupo.",
                    flush=True,
                )
                summary["group_errors"].append({
                    "group": f"{prob}/{lang}",
                    "perf_n": perf_n,
                    "perf_n_source": perf_n_source,
                    "stage": "baseline_perf_verification",
                    "reason": msg,
                })
                _save_summary(dest_root, summary)
                continue

            for cand in cands:
                try:
                    c_cmd = mei.prepare_run_command(cand, prob, os.path.join(tmp_build, cand.name))
                    c_info = mei.compute_command_output_sha256(
                        c_cmd, perf_n, binary=binary, timeout=verify_timeout
                    )
                    if c_info["sha256"] == ref_info["sha256"]:
                        valid_cands.append(cand)
                    else:
                        summary["perf_verification_failures"].append({
                            "group": f"{prob}/{lang}",
                            "perf_n": perf_n,
                            "candidate": cand.name,
                            "reason": (
                                f"SHA-256 mismatch em N={perf_n}: "
                                f"{c_info['sha256'][:16]} != {ref_info['sha256'][:16]}"
                            ),
                        })
                except Exception as exc:
                    summary["perf_verification_failures"].append({
                        "group": f"{prob}/{lang}",
                        "perf_n": perf_n,
                        "candidate": cand.name,
                        "reason": f"{type(exc).__name__}: {exc}",
                    })

        if not valid_cands:
            print(
                f"[AVISO] {prob}/{lang}: nenhum candidato passou no SHA-256 em N={perf_n} ({perf_n_source}).",
                flush=True,
            )
            _save_summary(dest_root, summary)
            continue

        print(
            f"[MEDIR] {prob}/{lang} (N={perf_n}, {perf_n_source}): baseline + {len(valid_cands)} candidato(s) "
            f"({batches} lotes x {runs_per_batch} rodadas)",
            flush=True,
        )
        kwargs: dict[str, Any] = {}
        if tracker_factory is not None:
            kwargs["tracker_factory"] = tracker_factory
        if telemetry_fn is not None:
            kwargs["telemetry_fn"] = telemetry_fn
        if sleep_fn is not None:
            kwargs["sleep_fn"] = sleep_fn

        try:
            mei.run_interleaved_measurement(
                problema=prob,
                impls=[base_impl, *valid_cands],
                perf_n=perf_n,
                out_dir=group_dir,
                batches=batches,
                runs_per_batch=runs_per_batch,
                order=order,
                seed=seed,
                warmup=warmup,
                cooldown=cooldown,
                batch_cooldown=batch_cooldown,
                country_iso_code=country,
                prevalidate_suite="all",
                verify_perf_output=True,
                reference_impl="baseline",
                verify_timeout=verify_timeout,
                **kwargs,
            )

            # Gera análise estatística e tabela LaTeX para cada candidato vs baseline
            for cand in valid_cands:
                ae.main([
                    "--interleaved-csv", interleaved_csv,
                    "--baseline-name", "baseline",
                    "--candidate-name", cand.name,
                    "--baseline-label", f"CLBG {prob} ({lang}, N={perf_n})",
                    "--candidate-label", cand.name,
                    "--csv-out", os.path.join(group_dir, f"estatistica_{cand.name}.csv"),
                    "--latex-out", os.path.join(group_dir, f"tabela_latex_{cand.name}.tex"),
                ])
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"[ERRO MEDICAO] {prob}/{lang} (N={perf_n}): {msg} — continuando próximos grupos.", flush=True)
            summary["group_errors"].append({
                "group": f"{prob}/{lang}",
                "perf_n": perf_n,
                "perf_n_source": perf_n_source,
                "stage": "interleaved_measurement",
                "reason": msg,
            })
            _save_summary(dest_root, summary)
            continue

        summary["groups_measured"].append(
            f"{prob}/{lang} (N={perf_n}, {perf_n_source}, {len(valid_cands)} candidato(s))"
        )
        _save_summary(dest_root, summary)

    _save_summary(dest_root, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", required=True, help="Diretório gerado por executar_experimento.py")
    parser.add_argument("--out-dir", default="", help="Diretório destino (padrão: <exp-dir>/medicoes_energia)")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--runs-per-batch", type=int, default=10)
    parser.add_argument("--order", choices=("alternate", "random"), default="alternate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--batch-cooldown", type=float, default=10.0)
    parser.add_argument("--country", default="BRA")
    parser.add_argument("--verify-timeout", type=float, default=300.0)
    parser.add_argument(
        "--calibrate-python-n",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Usa valores de N calibrados para Python puro nos problemas pesados "
            "(binary-trees=18, fannkuch-redux=10, spectral-norm=1500, mandelbrot=4000, fasta=5M), "
            "mantendo N oficial CLBG em C++/Java/pidigits (padrão: ativado)"
        ),
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    grouped = select_approved_candidates(args.exp_dir)
    if args.dry_run:
        print("=== Plano de Medição dos Aprovados (dry-run) ===")
        print(f"  Experimento: {args.exp_dir}")
        print(f"  Grupos (problema/linguagem): {len(grouped)}")
        for (prob, lang), cands in grouped.items():
            perf_n, src = resolve_perf_n(prob, lang, calibrate_python_n=args.calibrate_python_n)
            print(f"  - {prob}/{lang} (N={perf_n}, {src}): baseline + {len(cands)} candidato(s)")
        return 0

    if not grouped:
        print("Nenhuma implementação aprovada (diff_correto == 'sim') encontrada para medir.")
        return 0

    summary = run_measurements_for_experiment(
        exp_dir=args.exp_dir,
        out_root=args.out_dir or None,
        batches=args.batches,
        runs_per_batch=args.runs_per_batch,
        order=args.order,
        seed=args.seed,
        warmup=args.warmup,
        cooldown=args.cooldown,
        batch_cooldown=args.batch_cooldown,
        country=args.country,
        verify_timeout=args.verify_timeout,
        resume=args.resume,
        calibrate_python_n=args.calibrate_python_n,
    )
    print(
        f"\nMedições finalizadas: {len(summary['groups_measured'])} grupo(s) medido(s), "
        f"{len(summary['groups_skipped_resume'])} pulado(s), "
        f"{len(summary['perf_verification_failures'])} falha(s) em SHA-256 perf N, "
        f"{len(summary['group_errors'])} erro(s) de grupo."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
