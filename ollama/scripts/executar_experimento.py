#!/usr/bin/env python3
"""
Orquestrador experimental unificado para avaliação de SLMs locais no CLBG.

Implementa três melhorias metodológicas sobre o pipeline original:
1. Item 4 (Desenho fatorial + baseline direto):
   - `--mode crossed`: cruza TODOS os prompts aprovados de todos os geradores
     de prompt com TODOS os geradores de código (matriz completa M x N),
     eliminando o confundimento do pareamento 1-para-1.
   - `--mode direct`: envia os guide prompts (meta-prompts) diretamente aos
     modelos de código em 1 estágio (baseline single-stage).
   - `--mode paired`: mantém o pareamento original 1-para-1 para comparação.
   - `--mode all`: executa `crossed` + `direct` no mesmo experimento.
2. Item 5 (Controle de estocasticidade e pass@k):
   - Fixa `options.seed` determinístico em cada chamada ao Ollama.
   - Suporta múltiplas amostras por combinação (`--samples-temp0`, `--samples-temp07`).
   - Calcula o estimador não enviesado `pass@k` (Chen et al., 2021) via `math.comb`.
3. Item 8 (Feedback iterativo / repair loop):
   - Permite até `--max-repairs R` iterações de correção alimentadas pelo
     diagnóstico real (extração, erro de compilação, erro de execução/timeout
     ou divergência nos casos de validação).
   - Compara métricas iniciais (`attempt=0`) vs finais (após reparo).

Exemplos:
  python3 scripts/executar_experimento.py --mode all --dry-run
  python3 scripts/executar_experimento.py --mode crossed --problems pidigits \\
      --samples-temp0 1 --samples-temp07 5 --max-repairs 2 --base-seed 42
"""
from __future__ import annotations

import argparse
import csv
import datetime
import difflib
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import extrair_codigo as ec
import validar_codigo as vc

DEFAULT_PROBLEMS = [
    "binary-trees",
    "fannkuch-redux",
    "fasta",
    "mandelbrot",
    "pidigits",
    "spectral-norm",
]
DEFAULT_PROMPT_MODELS = ["qwen3-1.7b", "gemma3-4b", "mistral-7b", "ministral-3.3b"]
DEFAULT_CODE_MODELS = ["llama3.1-8b", "qwen2.5-coder-3b", "qwen2.5-coder-7b", "codegemma-7b"]
DEFAULT_STRATEGIES = ["cot", "fewshot"]
DEFAULT_TEMPS = ["0", "0.7"]
DEFAULT_LANGUAGES = ["cpp", "java", "python"]
LANG_TO_EXT = {"cpp": "cpp", "java": "java", "python": "py"}


@dataclass(frozen=True)
class ExperimentTask:
    mode: str  # "paired" | "crossed" | "direct"
    problema: str
    prompt_source: str  # modelo de prompt ou "direct-guide"
    code_model: str
    estrategia: str
    temperatura: str  # "0" ou "0.7"
    linguagem: str  # "cpp" | "java" | "python"
    prompt_file: str
    n_samples: int

    @property
    def ollama_model_name(self) -> str:
        suffix = "temp0" if self.temperatura in ("0", "0.0") else "temp07"
        return f"{self.code_model}-{suffix}"


# ----------------------- Estatística: pass@k (Item 5) ----------------------


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Estimador não enviesado de pass@k (Chen et al., 2021):
        pass@k = 1 - C(n - c, k) / C(n, k)
    Retorna 1.0 quando n - c < k.
    """
    if n < 1:
        raise ValueError(f"n deve ser >= 1, recebido {n}")
    if c < 0 or c > n:
        raise ValueError(f"c deve estar em [0, n], recebido c={c}, n={n}")
    if k < 1 or k > n:
        raise ValueError(f"k deve estar em [1, n], recebido k={k}, n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_seed(base_seed: int, sample_idx: int, attempt: int) -> int:
    """Seed determinístico por amostra e iteração de reparo."""
    if attempt == 0:
        return base_seed + sample_idx
    return base_seed + (sample_idx + 1) * 1000 + attempt


# ----------------------- Diagnóstico para Repair Loop ----------------------


def classify_failure(extraction_status: str, val: vc.ValidationSummary) -> str:
    if val.diff_correto == "sim":
        return "none"
    if extraction_status != "ok":
        return "extraction"
    if val.compilou == "nao":
        return "compilation"
    if val.executou == "nao":
        return "runtime"
    return "wrong_output"


def build_diagnostic_feedback(
    failure_category: str,
    val: vc.ValidationSummary,
    lang: str,
    diff_preview: str = "",
) -> str:
    cfg = ec.LANG_CONFIG[ec.normalize_lang(lang)]
    if failure_category == "extraction":
        return (
            "Failure category: extraction.\n"
            "No valid fenced code block was found in your previous response. "
            f"Return ONLY the complete, runnable {cfg['display']} program inside a single "
            f"```{cfg['fence_tag']} ... ``` block."
        )
    if failure_category == "compilation":
        return (
            "Failure category: compilation.\n"
            f"Compiler/syntax error:\n{val.motivo_falha}\n"
            "Fix all compilation and type/import errors."
        )
    if failure_category == "runtime":
        return (
            "Failure category: runtime.\n"
            f"Passed cases: {val.casos_aprovados_str}. Failed: {val.casos_falhos_str}.\n"
            f"Runtime error / timeout:\n{val.motivo_falha}\n"
            "Ensure the program reads N from command-line arguments (not stdin), "
            "avoids runtime exceptions, and finishes well within the timeout."
        )
    # wrong_output
    parts = [
        "Failure category: wrong_output.",
        f"Passed cases: {val.casos_aprovados_str}.",
        f"Failed cases: {val.casos_falhos_str}.",
        "The program compiled and ran, but its stdout did not match the exact CLBG reference.",
    ]
    if diff_preview.strip():
        parts.append(f"Unified diff preview (actual vs expected):\n{diff_preview.strip()}")
    parts.append("Check algorithm formulas, constants, edge cases, and exact output formatting.")
    return "\n".join(parts)


def make_text_diff_preview(actual_path: str, ref_path: str, max_lines: int = 24) -> str:
    """Gera um preview curto de diff unificado para problemas de saída textual."""
    if not (os.path.isfile(actual_path) and os.path.isfile(ref_path)):
        return ""
    with open(actual_path, encoding="utf-8", errors="replace") as f_act, open(
        ref_path, encoding="utf-8", errors="replace"
    ) as f_ref:
        act_lines = f_act.read().splitlines()
        ref_lines = f_ref.read().splitlines()
    diff = list(
        difflib.unified_diff(
            act_lines[:40],
            ref_lines[:40],
            fromfile="actual",
            tofile="expected",
            lineterm="",
            n=2,
        )
    )
    if len(diff) > max_lines:
        diff = diff[:max_lines] + ["... (truncated)"]
    return "\n".join(diff)


# ----------------------- Construção do Plano (Item 4) ----------------------


def _read_approved_combos(aprovados_path: str) -> list[tuple[str, str, str]]:
    """Lê prompts-aprovados/<problema>/<modelo>.txt -> [(estrategia, temp, lang), ...]."""
    if not os.path.isfile(aprovados_path):
        return []
    combos: list[tuple[str, str, str]] = []
    with open(aprovados_path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("/")
            if len(parts) != 3:
                continue
            strat, temp_dir, lang = parts
            temp = temp_dir.replace("temp_", "")
            combos.append((strat, temp, lang))
    return combos


def order_experiment_plan(
    tasks: list[ExperimentTask],
    group_by_model: bool = True,
) -> list[ExperimentTask]:
    """
    Ordena as tarefas do plano experimental.

    Quando `group_by_model=True`, agrupa tarefas pelo mesmo modelo Ollama
    (`code_model`, `temperatura`) para evitar recargas repetidas de pesos na
    VRAM (*model thrashing*), mantendo ordem determinística internamente.
    """
    if not group_by_model:
        return list(tasks)
    return sorted(
        tasks,
        key=lambda t: (
            t.code_model,
            t.temperatura,
            t.ollama_model_name,
            t.mode,
            t.problema,
            t.estrategia,
            t.linguagem,
            t.prompt_source,
        ),
    )


def count_model_switches(tasks: list[ExperimentTask]) -> int:
    """Conta quantas transições de modelo Ollama ocorrem ao longo da lista de tarefas."""
    if len(tasks) <= 1:
        return 0
    return sum(
        1
        for prev, cur in zip(tasks, tasks[1:])
        if prev.ollama_model_name != cur.ollama_model_name
    )


def build_experiment_plan(
    base_dir: str,
    mode: str,
    problems: list[str],
    prompt_models: list[str],
    code_models: list[str],
    strategies: list[str],
    temps: list[str],
    languages: list[str],
    samples_temp0: int = 1,
    samples_temp07: int = 5,
    group_by_model: bool = True,
) -> list[ExperimentTask]:
    """Constrói o plano experimental para modo paired, crossed, direct ou all."""
    if mode not in ("paired", "crossed", "direct", "all"):
        raise ValueError(f"Modo inválido: {mode!r}")

    modes_to_run = ["crossed", "direct"] if mode == "all" else [mode]
    tasks: list[ExperimentTask] = []

    # Mapeamento reverso prompt_model -> code_model para modo paired
    prompt_to_code = {p: c for c, p in vc.PAREADO.items()}

    def _n_samples(t: str) -> int:
        return samples_temp0 if t in ("0", "0.0") else samples_temp07

    for m in modes_to_run:
        if m in ("paired", "crossed"):
            for problema in problems:
                for p_model in prompt_models:
                    aprovados_path = os.path.join(
                        base_dir, "prompts-aprovados", problema, f"{p_model}.txt"
                    )
                    combos = _read_approved_combos(aprovados_path)
                    target_code_models = (
                        [prompt_to_code[p_model]]
                        if m == "paired" and p_model in prompt_to_code
                        else list(code_models)
                    )
                    target_code_models = [c for c in target_code_models if c in code_models]

                    for strat, temp, lang in combos:
                        if strat not in strategies or temp not in temps or lang not in languages:
                            continue
                        prompt_file = os.path.join(
                            base_dir, "outputs", problema, p_model, strat, f"temp_{temp}", f"{lang}.txt"
                        )
                        if not os.path.isfile(prompt_file):
                            continue
                        for c_model in target_code_models:
                            tasks.append(
                                ExperimentTask(
                                    mode=m,
                                    problema=problema,
                                    prompt_source=p_model,
                                    code_model=c_model,
                                    estrategia=strat,
                                    temperatura=temp,
                                    linguagem=lang,
                                    prompt_file=prompt_file,
                                    n_samples=_n_samples(temp),
                                )
                            )
        elif m == "direct":
            for problema in problems:
                for strat in strategies:
                    for lang in languages:
                        meta_file = os.path.join(
                            base_dir, "meta-prompts", problema, f"{strat}-{lang}.txt"
                        )
                        if not os.path.isfile(meta_file):
                            continue
                        for temp in temps:
                            for c_model in code_models:
                                tasks.append(
                                    ExperimentTask(
                                        mode="direct",
                                        problema=problema,
                                        prompt_source="direct-guide",
                                        code_model=c_model,
                                        estrategia=strat,
                                        temperatura=temp,
                                        linguagem=lang,
                                        prompt_file=meta_file,
                                        n_samples=_n_samples(temp),
                                    )
                                )

    return order_experiment_plan(tasks, group_by_model=group_by_model)


# ------------------------- Cliente HTTP do Ollama --------------------------


def get_installed_ollama_models(ollama_host: str, timeout: int = 15) -> set[str]:
    url = f"{ollama_host.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {m["name"].split(":")[0] for m in data.get("models", [])}


def call_ollama_generate(
    ollama_host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    seed: int,
    timeout: int = 300,
) -> dict[str, Any]:
    url = f"{ollama_host.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "options": {"seed": seed},
    }
    body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        api_data = json.loads(resp.read().decode("utf-8"))
    if api_data.get("error"):
        raise RuntimeError(f"Erro da API do Ollama ({model}): {api_data['error']}")
    return api_data


# ------------------------ Execução e Repair Loop ---------------------------


def _default_inference_tracker_factory(
    project_name: str,
    country_iso_code: str,
    output_dir: str,
    output_file: str,
):
    """
    Usa tracking_mode='machine' pois o Ollama executa em um processo servidor
    separado do script Python (tracking_mode='process' ignoraria a inferência).
    """
    from codecarbon import OfflineEmissionsTracker  # type: ignore

    return OfflineEmissionsTracker(
        project_name=project_name,
        country_iso_code=country_iso_code,
        tracking_mode="machine",
        output_dir=output_dir,
        output_file=output_file,
        save_to_api=False,
        log_level="error",
    )


def _extract_inference_energy(tracker: Any, emissions_kg: float | None) -> dict[str, float]:
    data = getattr(tracker, "final_emissions_data", None)

    def _get(attr: str, default: float = 0.0) -> float:
        val = getattr(data, attr, None) if data is not None else None
        return float(val) if val is not None else default

    cpu_e = _get("cpu_energy", 0.0)
    gpu_e = _get("gpu_energy", 0.0)
    ram_e = _get("ram_energy", 0.0)
    total_e = _get("energy_consumed", cpu_e + gpu_e + ram_e)
    co2_g = _get("emissions", float(emissions_kg or 0.0)) * 1000.0
    return {
        "inference_energy_kwh": total_e,
        "inference_cpu_energy_kwh": cpu_e,
        "inference_gpu_energy_kwh": gpu_e,
        "inference_ram_energy_kwh": ram_e,
        "inference_emissions_g": co2_g,
    }


def run_task_sample(
    task: ExperimentTask,
    sample_idx: int,
    out_root: str,
    ollama_host: str,
    base_seed: int,
    max_repairs: int,
    suite: str,
    api_timeout: int = 300,
    track_inference_energy: bool = False,
    country_iso_code: str = "BRA",
    inference_tracker_factory: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Executa 1 amostra (attempt 0 + até max_repairs tentativas de reparo)."""
    with open(task.prompt_file, encoding="utf-8", errors="replace") as f:
        raw_prompt_src = f.read()

    if task.mode == "direct":
        base_system, base_user = ec.prepare_direct_prompt(
            raw_prompt_src, task.linguagem, strategy=task.estrategia
        )
    else:
        base_system, base_user = ec.prepare_prompt(raw_prompt_src, task.linguagem)

    ext = LANG_TO_EXT[task.linguagem]
    tool = vc.VALIDACAO[task.problema]["tool"]
    casos = vc.obter_casos(task.problema, suite=suite)

    sample_dir = os.path.join(
        out_root,
        task.mode,
        task.problema,
        task.prompt_source,
        task.code_model,
        task.estrategia,
        f"temp_{task.temperatura}",
        task.linguagem,
        f"sample_{sample_idx}",
    )
    os.makedirs(sample_dir, exist_ok=True)

    rows: list[dict[str, Any]] = []
    current_system = base_system
    current_user = base_user
    prev_failure_category = ""

    for attempt in range(max_repairs + 1):
        seed = compute_seed(base_seed, sample_idx, attempt)
        attempt_dir = os.path.join(sample_dir, f"attempt_{attempt}")
        os.makedirs(attempt_dir, exist_ok=True)

        inf_energy: dict[str, Any] = {
            "inference_energy_kwh": "",
            "inference_cpu_energy_kwh": "",
            "inference_gpu_energy_kwh": "",
            "inference_ram_energy_kwh": "",
            "inference_emissions_g": "",
        }
        api_data: dict[str, Any] | None = None
        api_error_msg = ""
        for api_try in range(2):
            if track_inference_energy:
                factory = inference_tracker_factory or _default_inference_tracker_factory
                tracker = factory(
                    project_name=f"infer/{task.mode}/{task.problema}/{task.code_model}",
                    country_iso_code=country_iso_code,
                    output_dir=out_root,
                    output_file="codecarbon_inferencia.csv",
                )
                tracker.start()
                try:
                    api_data = call_ollama_generate(
                        ollama_host=ollama_host,
                        model=task.ollama_model_name,
                        system_prompt=current_system,
                        user_prompt=current_user,
                        seed=seed,
                        timeout=api_timeout,
                    )
                    api_error_msg = ""
                except Exception as exc:
                    api_error_msg = f"{type(exc).__name__}: {exc}"
                finally:
                    emissions_kg = tracker.stop()
                inf_energy = _extract_inference_energy(tracker, emissions_kg)
            else:
                try:
                    api_data = call_ollama_generate(
                        ollama_host=ollama_host,
                        model=task.ollama_model_name,
                        system_prompt=current_system,
                        user_prompt=current_user,
                        seed=seed,
                        timeout=api_timeout,
                    )
                    api_error_msg = ""
                except Exception as exc:
                    api_error_msg = f"{type(exc).__name__}: {exc}"
            if api_data is not None:
                break
            if api_try == 0:
                time.sleep(3.0)

        if api_data is None:
            rows.append(
                {
                    "mode": task.mode,
                    "problema": task.problema,
                    "prompt_source": task.prompt_source,
                    "code_model": task.code_model,
                    "estrategia": task.estrategia,
                    "temperatura": task.temperatura,
                    "linguagem": task.linguagem,
                    "sample": sample_idx,
                    "attempt": attempt,
                    "seed": seed,
                    "repaired_from": prev_failure_category,
                    "extraction_status": "api_error",
                    "extraction_method": "none",
                    "compilou": "-",
                    "executou": "-",
                    "diff_correto": "-",
                    "failure_category": "api_error",
                    "casos_aprovados": f"0/{len(casos)}",
                    "casos_falhos": "",
                    "motivo_falha": api_error_msg[:200],
                    "code_path": "",
                    "prompt_eval_count": "",
                    "eval_count": "",
                    "total_duration_ns": "",
                    **inf_energy,
                }
            )
            break

        raw_response = api_data.get("response", "")
        ext_res = ec.extract_code(raw_response, task.linguagem)

        code_path = os.path.join(attempt_dir, f"{task.problema}.{ext}")
        raw_path = os.path.join(attempt_dir, f"{task.problema}.raw.txt")
        meta_path = os.path.join(attempt_dir, f"{task.problema}.meta.json")
        val_path = os.path.join(attempt_dir, "validation.json")

        with open(raw_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(raw_response)

        code_to_write = (
            ext_res.code
            if ext_res.status == "ok"
            else ec.failure_marker(task.linguagem, "no code block found in model response")
        )
        with open(code_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(code_to_write.rstrip("\n") + "\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            val_res = vc.valida_casos(
                ext, code_path, casos, tool, tmpdir, problema=task.problema
            )
            # Para problemas textuais com saída divergente, gera diff curto no 1º caso falho
            diff_preview = ""
            if (
                val_res.diff_correto == "nao"
                and tool == "diff"
                and attempt < max_repairs
                and val_res.executou == "sim"
            ):
                for idx, caso in enumerate(casos):
                    cand_out = os.path.join(tmpdir, f"output_{idx}.txt")
                    if os.path.isfile(cand_out) and os.path.isfile(caso.ref_path):
                        ok_case, _ = vc.compara(cand_out, caso.ref_path, tool)
                        if not ok_case:
                            diff_preview = make_text_diff_preview(cand_out, caso.ref_path)
                            break

        failure_cat = classify_failure(ext_res.status, val_res)

        meta = {
            "mode": task.mode,
            "problema": task.problema,
            "prompt_source": task.prompt_source,
            "code_model": task.code_model,
            "ollama_model": task.ollama_model_name,
            "estrategia": task.estrategia,
            "temperatura": task.temperatura,
            "linguagem": task.linguagem,
            "sample": sample_idx,
            "attempt": attempt,
            "seed": seed,
            "extraction_status": ext_res.status,
            "extraction_method": ext_res.method,
            "blocks_found": ext_res.blocks_found,
            "selected_block_closed": ext_res.selected_block_closed,
            "had_think_block": ext_res.had_think_block,
            "done_reason": api_data.get("done_reason"),
            "prompt_eval_count": api_data.get("prompt_eval_count"),
            "eval_count": api_data.get("eval_count"),
            "total_duration_ns": api_data.get("total_duration"),
            **inf_energy,
        }
        with open(meta_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
            f.write("\n")

        val_dict = {
            "compilou": val_res.compilou,
            "executou": val_res.executou,
            "diff_correto": val_res.diff_correto,
            "failure_category": failure_cat,
            "casos_aprovados": val_res.casos_aprovados_str,
            "casos_falhos": val_res.casos_falhos_str,
            "motivo_falha": val_res.motivo_falha,
        }
        with open(val_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(val_dict, f, indent=2, ensure_ascii=False)
            f.write("\n")

        rows.append(
            {
                "mode": task.mode,
                "problema": task.problema,
                "prompt_source": task.prompt_source,
                "code_model": task.code_model,
                "estrategia": task.estrategia,
                "temperatura": task.temperatura,
                "linguagem": task.linguagem,
                "sample": sample_idx,
                "attempt": attempt,
                "seed": seed,
                "repaired_from": prev_failure_category,
                "extraction_status": ext_res.status,
                "extraction_method": ext_res.method,
                "compilou": val_res.compilou,
                "executou": val_res.executou,
                "diff_correto": val_res.diff_correto,
                "failure_category": failure_cat,
                "casos_aprovados": val_res.casos_aprovados_str,
                "casos_falhos": val_res.casos_falhos_str,
                "motivo_falha": val_res.motivo_falha,
                "code_path": os.path.relpath(code_path, out_root).replace("\\", "/"),
                "prompt_eval_count": api_data.get("prompt_eval_count", ""),
                "eval_count": api_data.get("eval_count", ""),
                "total_duration_ns": api_data.get("total_duration", ""),
                **inf_energy,
            }
        )

        if val_res.diff_correto == "sim":
            break

        if attempt < max_repairs:
            prev_failure_category = failure_cat
            feedback = build_diagnostic_feedback(
                failure_category=failure_cat,
                val=val_res,
                lang=task.linguagem,
                diff_preview=diff_preview,
            )
            current_system, current_user = ec.build_repair_prompt(
                original_user_prompt=base_user,
                previous_code=ext_res.code if ext_res.status == "ok" else "",
                feedback=feedback,
                lang=task.linguagem,
                attempt=attempt + 1,
            )

    return rows


# ----------------------- Agregação de Resultados ---------------------------


def summarize_experiment(
    detailed_rows: list[dict[str, Any]],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Agrega `detailed_rows` em:
    1) `task_summary`: pass@k inicial vs final por tarefa (mode, problema,
       prompt_source, code_model, estrategia, temperatura, linguagem).
    2) `matrix_summary`: visão consolidada por (mode, prompt_source, code_model)
       para análise fatorial 4x4 e comparação direta 1-estágio vs 2-estágios.
    """
    # Agrupa tentativas por (task_key, sample)
    by_task_sample: dict[tuple, dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in detailed_rows:
        tkey = (
            row["mode"],
            row["problema"],
            row["prompt_source"],
            row["code_model"],
            row["estrategia"],
            row["temperatura"],
            row["linguagem"],
        )
        by_task_sample[tkey][int(row["sample"])].append(row)

    task_summary: list[dict[str, Any]] = []
    by_matrix: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    def _opt_float(val: Any) -> float | None:
        if val in ("", None):
            return None
        return float(val)

    for tkey in sorted(by_task_sample):
        mode, problema, prompt_source, code_model, strat, temp, lang = tkey
        samples_map = by_task_sample[tkey]
        n = len(samples_map)
        c_initial = 0
        c_final = 0
        comp_initial = 0
        comp_final = 0
        exec_final = 0
        total_attempts = 0
        inf_kwh_sum = 0.0
        inf_co2_sum = 0.0
        has_inf_energy = False

        for sample_rows in samples_map.values():
            ordered = sorted(sample_rows, key=lambda r: int(r["attempt"]))
            first = ordered[0]
            last = ordered[-1]
            total_attempts += len(ordered)

            for r in ordered:
                e_val = _opt_float(r.get("inference_energy_kwh"))
                co2_val = _opt_float(r.get("inference_emissions_g"))
                if e_val is not None:
                    has_inf_energy = True
                    inf_kwh_sum += e_val
                if co2_val is not None:
                    has_inf_energy = True
                    inf_co2_sum += co2_val

            if first["compilou"] != "nao":
                comp_initial += 1
            if first["diff_correto"] == "sim":
                c_initial += 1

            if last["compilou"] != "nao":
                comp_final += 1
            if last["executou"] == "sim":
                exec_final += 1
            if any(r["diff_correto"] == "sim" for r in ordered):
                c_final += 1

        entry: dict[str, Any] = {
            "mode": mode,
            "problema": problema,
            "prompt_source": prompt_source,
            "code_model": code_model,
            "estrategia": strat,
            "temperatura": temp,
            "linguagem": lang,
            "n_samples": n,
            "total_attempts": total_attempts,
            "c_initial": c_initial,
            "c_final": c_final,
            "recovered_by_repair": c_final - c_initial,
            "compile_rate_initial": round(comp_initial / n, 4),
            "compile_rate_final": round(comp_final / n, 4),
            "exec_rate_final": round(exec_final / n, 4),
            "inference_energy_kwh_total": round(inf_kwh_sum, 8) if has_inf_energy else "",
            "inference_co2_g_total": round(inf_co2_sum, 6) if has_inf_energy else "",
        }
        for k in k_values:
            if k <= n:
                entry[f"pass@{k}_initial"] = round(pass_at_k(n, c_initial, k), 4)
                entry[f"pass@{k}_final"] = round(pass_at_k(n, c_final, k), 4)
            else:
                entry[f"pass@{k}_initial"] = ""
                entry[f"pass@{k}_final"] = ""

        task_summary.append(entry)
        by_matrix[(mode, prompt_source, code_model)].append(entry)

    matrix_summary: list[dict[str, Any]] = []
    for mkey in sorted(by_matrix):
        mode, prompt_source, code_model = mkey
        items = by_matrix[mkey]
        n_tasks = len(items)
        total_samples = sum(it["n_samples"] for it in items)
        c_init_tot = sum(it["c_initial"] for it in items)
        c_fin_tot = sum(it["c_final"] for it in items)
        mean_pass1_init = sum(float(it["pass@1_initial"]) for it in items) / n_tasks
        mean_pass1_fin = sum(float(it["pass@1_final"]) for it in items) / n_tasks
        mean_comp_fin = sum(float(it["compile_rate_final"]) for it in items) / n_tasks
        mean_exec_fin = sum(float(it["exec_rate_final"]) for it in items) / n_tasks

        inf_items = [it for it in items if it["inference_energy_kwh_total"] != ""]
        if inf_items:
            tot_inf_kwh = sum(float(it["inference_energy_kwh_total"]) for it in inf_items)
            tot_inf_co2 = sum(float(it["inference_co2_g_total"]) for it in inf_items)
            amort_kwh: Any = round(tot_inf_kwh / c_fin_tot, 8) if c_fin_tot > 0 else "inf"
            amort_co2: Any = round(tot_inf_co2 / c_fin_tot, 6) if c_fin_tot > 0 else "inf"
            tot_inf_kwh_out: Any = round(tot_inf_kwh, 8)
            tot_inf_co2_out: Any = round(tot_inf_co2, 6)
        else:
            tot_inf_kwh_out = ""
            tot_inf_co2_out = ""
            amort_kwh = ""
            amort_co2 = ""

        matrix_summary.append(
            {
                "mode": mode,
                "prompt_source": prompt_source,
                "code_model": code_model,
                "n_tasks": n_tasks,
                "total_samples": total_samples,
                "c_initial_total": c_init_tot,
                "c_final_total": c_fin_tot,
                "recovered_by_repair": c_fin_tot - c_init_tot,
                "mean_pass@1_initial": round(mean_pass1_init, 4),
                "mean_pass@1_final": round(mean_pass1_fin, 4),
                "mean_compile_rate_final": round(mean_comp_fin, 4),
                "mean_exec_rate_final": round(mean_exec_fin, 4),
                "total_inference_energy_kwh": tot_inf_kwh_out,
                "total_inference_co2_g": tot_inf_co2_out,
                "amortized_kwh_per_correct": amort_kwh,
                "amortized_co2_g_per_correct": amort_co2,
            }
        )

    return task_summary, matrix_summary


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("paired", "crossed", "direct", "all"),
        default="crossed",
        help="Modo experimental: paired (1:1), crossed (matriz completa), direct (1 estágio), all (crossed+direct)",
    )
    parser.add_argument("--problems", default=",".join(DEFAULT_PROBLEMS))
    parser.add_argument("--prompt-models", default=",".join(DEFAULT_PROMPT_MODELS))
    parser.add_argument("--code-models", default=",".join(DEFAULT_CODE_MODELS))
    parser.add_argument("--strategies", default=",".join(DEFAULT_STRATEGIES))
    parser.add_argument("--temps", default=",".join(DEFAULT_TEMPS))
    parser.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    parser.add_argument("--samples-temp0", type=int, default=1, help="Número de amostras para temp=0")
    parser.add_argument("--samples-temp07", type=int, default=5, help="Número de amostras para temp=0.7")
    parser.add_argument("--base-seed", type=int, default=42, help="Seed base determinístico")
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=0,
        help="Número máximo de iterações de reparo por amostra (0 desativa repair loop)",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "canonical"),
        default="all",
        help="Suíte de validação: 'all' (canônico + casos de borda) ou 'canonical'",
    )
    parser.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        help="URL base do servidor Ollama",
    )
    parser.add_argument(
        "--base-dir",
        default=vc.BASE_DIR,
        help="Diretório raiz ollama/ (contendo outputs/, prompts-aprovados/, meta-prompts/)",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Diretório de saída do experimento (padrão: ollama/experimentos/run_<timestamp>)",
    )
    parser.add_argument("--api-timeout", type=int, default=300)
    parser.add_argument(
        "--track-inference-energy",
        action="store_true",
        help="Mede energia e CO2 da inferência no Ollama via CodeCarbon e calcula custo amortizado por solução correta",
    )
    parser.add_argument("--country", default="BRA", help="Código ISO do país para CodeCarbon (padrão: BRA)")
    parser.add_argument(
        "--group-by-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Agrupa tarefas pelo mesmo modelo Ollama para evitar trocas repetidas "
            "na VRAM (padrão: ativado; use --no-group-by-model para preservar ordem por problema)"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Retoma um experimento interrompido a partir de checkpoint_rows.jsonl "
            "no diretório --out-dir, pulando amostras já concluídas"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Exibe o plano experimental (contagem de tarefas/amostras/chamadas máximas) sem chamar o Ollama",
    )
    return parser


def _sample_key(row_or_task: dict[str, Any] | ExperimentTask, sample_idx: int | None = None) -> tuple[str, ...]:
    if isinstance(row_or_task, ExperimentTask):
        assert sample_idx is not None
        return (
            row_or_task.mode,
            row_or_task.problema,
            row_or_task.prompt_source,
            row_or_task.code_model,
            row_or_task.estrategia,
            str(row_or_task.temperatura),
            row_or_task.linguagem,
            str(sample_idx),
        )
    return (
        str(row_or_task["mode"]),
        str(row_or_task["problema"]),
        str(row_or_task["prompt_source"]),
        str(row_or_task["code_model"]),
        str(row_or_task["estrategia"]),
        str(row_or_task["temperatura"]),
        str(row_or_task["linguagem"]),
        str(row_or_task["sample"]),
    )


def load_checkpoint_rows(checkpoint_path: str) -> tuple[list[dict[str, Any]], set[tuple[str, ...]]]:
    """Carrega linhas já gravadas em checkpoint_rows.jsonl e o conjunto de amostras completas."""
    if not os.path.isfile(checkpoint_path):
        return [], set()
    rows: list[dict[str, Any]] = []
    completed: set[tuple[str, ...]] = set()
    with open(checkpoint_path, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Tolera eventual última linha truncada por queda abrupta
                continue
            if rec.get("_event") == "sample_done":
                completed.add(tuple(str(x) for x in rec["key"]))
            elif "mode" in rec and "sample" in rec:
                rows.append(rec)
    # Compatibilidade caso existam linhas sem marcador explícito
    if not completed and rows:
        for r in rows:
            completed.add(_sample_key(r))
    return rows, completed


def append_checkpoint_sample(
    checkpoint_path: str,
    sample_key: tuple[str, ...],
    sample_rows: list[dict[str, Any]],
) -> None:
    """Grava atomicamente (append + flush + fsync) as linhas e o marcador de fim de uma amostra."""
    with open(checkpoint_path, "a", encoding="utf-8", newline="\n") as f:
        for row in sample_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.write(json.dumps({"_event": "sample_done", "key": list(sample_key)}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _flush_summaries(out_dir: str, all_rows: list[dict[str, Any]]) -> None:
    if not all_rows:
        return
    task_summary, matrix_summary = summarize_experiment(all_rows)
    write_csv(os.path.join(out_dir, "resultados_detalhados.csv"), all_rows)
    write_csv(os.path.join(out_dir, "resumo_pass_at_k.csv"), task_summary)
    write_csv(os.path.join(out_dir, "resumo_matriz_modelos.csv"), matrix_summary)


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

    tasks = build_experiment_plan(
        base_dir=args.base_dir,
        mode=args.mode,
        problems=_parse_csv_list(args.problems),
        prompt_models=_parse_csv_list(args.prompt_models),
        code_models=_parse_csv_list(args.code_models),
        strategies=_parse_csv_list(args.strategies),
        temps=_parse_csv_list(args.temps),
        languages=_parse_csv_list(args.languages),
        samples_temp0=args.samples_temp0,
        samples_temp07=args.samples_temp07,
        group_by_model=args.group_by_model,
    )

    total_samples = sum(t.n_samples for t in tasks)
    max_calls = total_samples * (args.max_repairs + 1)
    model_switches = count_model_switches(tasks)

    if args.dry_run:
        by_mode: dict[str, int] = defaultdict(int)
        for t in tasks:
            by_mode[t.mode] += 1
        print("=== Plano Experimental (dry-run) ===")
        print(f"  Modo:                {args.mode}")
        print(f"  Tarefas totais:      {len(tasks)} ({dict(by_mode)})")
        print(f"  Amostras totais:     {total_samples}")
        print(f"  Max repairs/amostra: {args.max_repairs}")
        print(f"  Chamadas máximas:    {max_calls}")
        print(f"  Base seed:           {args.base_seed}")
        print(f"  Suite validação:     {args.suite}")
        print(
            f"  Agrupar por modelo:  {'sim' if args.group_by_model else 'nao'} "
            f"({model_switches} troca(s) de modelo)"
        )
        return 0

    if not tasks:
        print("ERRO: nenhuma tarefa encontrada para os filtros informados.", file=sys.stderr)
        return 1

    # Verifica disponibilidade dos modelos no Ollama antes de iniciar
    needed_models = sorted({t.ollama_model_name for t in tasks})
    try:
        installed = get_installed_ollama_models(args.ollama_host)
    except Exception as exc:
        print(f"ERRO: Ollama não respondeu em {args.ollama_host}: {exc}", file=sys.stderr)
        return 1

    missing = [m for m in needed_models if m not in installed]
    if missing:
        print(f"ERRO: modelos ausentes no Ollama: {', '.join(missing)}", file=sys.stderr)
        return 1

    if args.resume and not args.out_dir:
        print("ERRO: --resume exige informar --out-dir apontando para o experimento existente.", file=sys.stderr)
        return 1

    run_id = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(args.base_dir, "experimentos", run_id)
    os.makedirs(out_dir, exist_ok=True)
    checkpoint_path = os.path.join(out_dir, "checkpoint_rows.jsonl")

    all_rows: list[dict[str, Any]] = []
    completed_samples: set[tuple[str, ...]] = set()
    if args.resume and os.path.isfile(checkpoint_path):
        all_rows, completed_samples = load_checkpoint_rows(checkpoint_path)
        print(
            f"[RESUME] Retomando de {checkpoint_path}: "
            f"{len(completed_samples)} amostra(s) já concluída(s) ({len(all_rows)} registro(s)).",
            flush=True,
        )

    config_snapshot = {
        "mode": args.mode,
        "problems": _parse_csv_list(args.problems),
        "prompt_models": _parse_csv_list(args.prompt_models),
        "code_models": _parse_csv_list(args.code_models),
        "strategies": _parse_csv_list(args.strategies),
        "temps": _parse_csv_list(args.temps),
        "languages": _parse_csv_list(args.languages),
        "samples_temp0": args.samples_temp0,
        "samples_temp07": args.samples_temp07,
        "base_seed": args.base_seed,
        "max_repairs": args.max_repairs,
        "suite": args.suite,
        "group_by_model": args.group_by_model,
        "model_switches": model_switches,
        "track_inference_energy": args.track_inference_energy,
        "country_iso_code": args.country,
        "n_tasks": len(tasks),
        "total_samples": total_samples,
        "resumed": args.resume,
    }
    with open(os.path.join(out_dir, "config_experimento.json"), "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2, ensure_ascii=False)
        f.write("\n")

    for idx, task in enumerate(tasks, start=1):
        pending_samples = [
            s for s in range(task.n_samples)
            if _sample_key(task, s) not in completed_samples
        ]
        if not pending_samples:
            continue
        print(
            f"[{idx}/{len(tasks)}] {task.mode} | {task.problema} | "
            f"{task.prompt_source} -> {task.code_model} | {task.estrategia}/temp_{task.temperatura}/{task.linguagem} "
            f"({len(pending_samples)}/{task.n_samples} amostra(s) pendente(s), max_repairs={args.max_repairs})",
            flush=True,
        )
        for sample_idx in pending_samples:
            sample_rows = run_task_sample(
                task=task,
                sample_idx=sample_idx,
                out_root=out_dir,
                ollama_host=args.ollama_host,
                base_seed=args.base_seed,
                max_repairs=args.max_repairs,
                suite=args.suite,
                api_timeout=args.api_timeout,
                track_inference_energy=args.track_inference_energy,
                country_iso_code=args.country,
            )
            key = _sample_key(task, sample_idx)
            append_checkpoint_sample(checkpoint_path, key, sample_rows)
            completed_samples.add(key)
            all_rows.extend(sample_rows)
        _flush_summaries(out_dir, all_rows)

    _flush_summaries(out_dir, all_rows)

    print(f"\nExperimento concluído. Resultados salvos em: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
