#!/usr/bin/env python3
"""
Medição intercalada/randomizada de tempo, energia (decomposta em CPU/GPU/RAM)
e emissões de CO2 para implementações CLBG (Itens 9 e 10).

Recursos implementados:
- Ordem intercalada (`alternate`, invertendo quem inicia a cada lote) ou
  randomizada com seed (`random`) entre baseline e implementações SLM,
  mitigando deriva térmica (*thermal throttling*).
- Rodadas de *warm-up* descartadas (`--warmup`) e pausas de *cooldown*
  configuráveis entre execuções (`--cooldown`) e entre lotes (`--batch-cooldown`).
- Telemetria térmica e de carga do sistema (temperatura CPU/GPU, potência GPU
  via `nvidia-smi` e uso de CPU) registrada em cada rodada.
- Decomposição completa de energia do CodeCarbon: `cpu_energy`, `gpu_energy`,
  `ram_energy`, `energy_consumed`, `emissions` e `emissions_rate`.
- Suporte unificado para C++, Java e Python (compila C++/Java uma única vez
  com as flags oficiais do CLBG antes do início das medições).

Exemplo:
  python3 scripts/medir_energia_intercalado.py \\
    --problem pidigits --perf-n 10000 --batches 3 --runs-per-batch 10 \\
    --order alternate --warmup 1 --cooldown 2 --batch-cooldown 10 \\
    --impl baseline=scripts/metricas-codigo/pidigits_baseline_clbg_python/pidigits_baseline.py \\
    --impl codegemma-7b=codigo-final/pidigits/codegemma-7b/cot/temp_0/pidigits.py \\
    --out-dir resultados/pidigits_intercalado
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import validar_codigo as vc

PERF_EXEC_TIMEOUT = 300  # segundos por execução no N de desempenho CLBG

DEFAULT_PERF_N = {
    "binary-trees": "21",
    "fannkuch-redux": "12",
    "fasta": "25000000",
    "mandelbrot": "16000",
    "pidigits": "10000",
    "spectral-norm": "5500",
}


@dataclass(frozen=True)
class CandidateImpl:
    name: str
    src_path: str
    ext: str


@dataclass(frozen=True)
class ScheduleEntry:
    batch: int
    order_in_batch: int
    candidate: str
    run_index_for_candidate: int


def parse_impl_spec(raw: str) -> CandidateImpl:
    """Converte 'nome=caminho/arquivo.ext' em CandidateImpl."""
    if "=" not in raw:
        raise ValueError(f"Formato inválido para --impl: {raw!r}. Use nome=caminho.")
    name, path = raw.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"Nome ou caminho vazio em --impl: {raw!r}")
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext not in ("cpp", "java", "py"):
        raise ValueError(f"Extensão não suportada ({ext!r}) em {path!r}. Use .cpp, .java ou .py.")
    return CandidateImpl(name=name, src_path=os.path.abspath(path), ext=ext)


def build_interleaved_schedule(
    candidate_names: list[str],
    batches: int,
    runs_per_batch: int,
    order: str = "alternate",
    seed: int = 42,
) -> list[ScheduleEntry]:
    """
    Constrói a agenda de execuções intercaladas ou randomizadas por lote.

    - `alternate`: alterna os candidatos a cada execução e rotaciona o candidato
      inicial entre lotes (ex.: lote 1: A,B,A,B; lote 2: B,A,B,A), cancelando
      viés de aquecimento monotônico.
    - `random`: embaralha deterministicamente (com `seed`) todas as execuções
      dentro de cada lote mantendo contagens balanceadas por candidato.
    """
    if not candidate_names:
        raise ValueError("É necessário informar ao menos 1 candidato.")
    if batches < 1 or runs_per_batch < 1:
        raise ValueError("batches e runs_per_batch devem ser >= 1.")
    if order not in ("alternate", "random"):
        raise ValueError(f"Ordem inválida: {order!r}. Use 'alternate' ou 'random'.")

    rng = random.Random(seed)
    counts = {name: 0 for name in candidate_names}
    schedule: list[ScheduleEntry] = []

    for b in range(1, batches + 1):
        if order == "alternate":
            shift = (b - 1) % len(candidate_names)
            rotated = candidate_names[shift:] + candidate_names[:shift]
            batch_seq = [name for _ in range(runs_per_batch) for name in rotated]
        else:
            batch_seq = [name for name in candidate_names for _ in range(runs_per_batch)]
            rng.shuffle(batch_seq)

        for pos, name in enumerate(batch_seq, start=1):
            counts[name] += 1
            schedule.append(
                ScheduleEntry(
                    batch=b,
                    order_in_batch=pos,
                    candidate=name,
                    run_index_for_candidate=counts[name],
                )
            )
    return schedule


def capture_system_telemetry() -> dict[str, Any]:
    """
    Coleta telemetria térmica e de carga do sistema sem exigir permissões
    elevadas (retorna None nos sensores indisponíveis no ambiente).
    """
    telemetry: dict[str, Any] = {
        "cpu_temp_c": None,
        "gpu_temp_c": None,
        "gpu_power_w": None,
        "gpu_util_pct": None,
        "system_cpu_pct": None,
    }

    # 1) CPU usage & temperature via psutil (se instalado) ou /sys/class/thermal (Linux)
    try:
        import psutil  # type: ignore

        telemetry["system_cpu_pct"] = psutil.cpu_percent(interval=0.1)
        sensors_fn = getattr(psutil, "sensors_temperatures", None)
        if callable(sensors_fn):
            temps = sensors_fn() or {}
            for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "acpitz"):
                entries = temps.get(key)
                if entries:
                    vals = [e.current for e in entries if e.current is not None and e.current > 0]
                    if vals:
                        telemetry["cpu_temp_c"] = round(max(vals), 2)
                        break
    except Exception:
        pass

    if telemetry["cpu_temp_c"] is None and os.path.isdir("/sys/class/thermal"):
        try:
            readings = []
            for entry in sorted(os.listdir("/sys/class/thermal")):
                if not entry.startswith("thermal_zone"):
                    continue
                tfile = os.path.join("/sys/class/thermal", entry, "temp")
                if os.path.isfile(tfile):
                    val = int(open(tfile, encoding="utf-8").read().strip())
                    if 0 < val < 150000:
                        readings.append(val / 1000.0)
            if readings:
                telemetry["cpu_temp_c"] = round(max(readings), 2)
        except Exception:
            pass

    # 2) GPU NVIDIA via nvidia-smi (se disponível)
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 3:
                    telemetry["gpu_temp_c"] = float(parts[0]) if parts[0] not in ("", "N/A") else None
                    telemetry["gpu_power_w"] = float(parts[1]) if parts[1] not in ("", "N/A") else None
                    telemetry["gpu_util_pct"] = float(parts[2]) if parts[2] not in ("", "N/A") else None
        except Exception:
            pass

    return telemetry


def prepare_run_command(
    impl: CandidateImpl,
    problema: str,
    build_dir: str,
) -> list[str]:
    """Compila (se C++/Java) uma única vez e retorna o prefixo de execução."""
    os.makedirs(build_dir, exist_ok=True)
    if impl.ext == "py":
        import py_compile

        py_compile.compile(impl.src_path, doraise=True)
        return [sys.executable, *vc.PYTHON_RUN_FLAGS, impl.src_path]

    if impl.ext == "cpp":
        bin_name = f"{impl.name}.exe" if sys.platform == "win32" else impl.name
        binario = os.path.join(build_dir, bin_name)
        res = vc.compile_cpp_source(impl.src_path, binario, problema=problema)
        if res.returncode != 0:
            raise RuntimeError(f"Falha ao compilar {impl.name}: {res.stderr.strip()}")
        return [binario]

    if impl.ext == "java":
        with open(impl.src_path, encoding="utf-8", errors="replace") as f:
            codigo = f.read()
        classe, _ = vc.extract_java_main_class(codigo)
        if not classe:
            raise RuntimeError(f"Nenhuma classe Java encontrada em {impl.src_path}")
        class_dir = os.path.join(build_dir, impl.name)
        os.makedirs(class_dir, exist_ok=True)
        java_path = os.path.join(class_dir, f"{classe}.java")
        shutil.copy(impl.src_path, java_path)
        res = subprocess.run(
            ["javac", *vc.JAVA_COMPILE_FLAGS, java_path],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Falha ao compilar {impl.name}: {res.stderr.strip()}")
        return ["java", "-cp", class_dir, classe]

    raise ValueError(f"Extensão não suportada: {impl.ext}")


def compute_command_output_sha256(
    run_cmd: list[str],
    perf_n: str,
    binary: bool = False,
    timeout: float = 300.0,
    chunk_size: int = 65536,
) -> dict[str, Any]:
    """
    Executa `run_cmd + [perf_n]` e calcula o SHA-256 da saída em streaming
    (sem carregar grandes saídas como fasta N=25M ou mandelbrot N=16000 na RAM).

    - `binary=True` (problemas `cmp`, ex. mandelbrot): hash exato dos bytes crus.
    - `binary=False` (problemas `diff`): normaliza CRLF (`\\r\\n`) -> LF (`\\n`)
      em streaming, preservando paridade entre Windows e Linux.
    """
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [*run_cmd, perf_n],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass

    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            data = proc.stderr.read(8192)
            if not data:
                break
            stderr_chunks.append(data)

    timer = threading.Timer(timeout, _on_timeout)
    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    timer.start()
    stderr_thread.start()

    hasher = hashlib.sha256()
    total_bytes = 0
    pending_cr = False

    try:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(chunk_size)
            if not chunk:
                break
            if binary:
                hasher.update(chunk)
                total_bytes += len(chunk)
            else:
                if pending_cr:
                    if chunk.startswith(b"\n"):
                        # O '\r' anterior fazia parte de '\r\n'
                        pending_cr = False
                    else:
                        hasher.update(b"\r")
                        total_bytes += 1
                        pending_cr = False
                if chunk.endswith(b"\r"):
                    pending_cr = True
                    chunk = chunk[:-1]
                normalized = chunk.replace(b"\r\n", b"\n")
                if normalized:
                    hasher.update(normalized)
                    total_bytes += len(normalized)
        if not binary and pending_cr:
            hasher.update(b"\r")
            total_bytes += 1
        proc.wait()
    finally:
        timer.cancel()
        stderr_thread.join(timeout=5.0)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()

    elapsed_s = time.perf_counter() - t0
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

    if timed_out:
        raise RuntimeError(f"Timeout ({timeout}s) ao verificar saída em N={perf_n}")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Erro de execução (exit {proc.returncode}) ao verificar saída em N={perf_n}: "
            f"{stderr_text[:200]}"
        )

    return {
        "sha256": hasher.hexdigest(),
        "bytes": total_bytes,
        "elapsed_s": round(elapsed_s, 4),
        "returncode": proc.returncode,
    }


def verify_perf_outputs_sha256(
    problema: str,
    perf_n: str,
    run_cmds: dict[str, list[str]],
    reference_name: str | None = None,
    reference_cmd: list[str] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """
    Verifica a corretude de todos os candidatos no próprio `N` de desempenho
    comparando o SHA-256 em streaming de cada saída contra a implementação de referência.

    Executa fora da janela cronometrada/energética do CodeCarbon.
    """
    if not run_cmds:
        raise ValueError("run_cmds não pode estar vazio")

    binary = vc.VALIDACAO.get(problema, {}).get("tool") == "cmp"
    results: dict[str, dict[str, Any]] = {}

    if reference_cmd is not None:
        ref_label = reference_name or "external_reference"
        ref_info = compute_command_output_sha256(
            reference_cmd, perf_n, binary=binary, timeout=timeout
        )
    else:
        if reference_name is not None:
            if reference_name not in run_cmds:
                raise ValueError(
                    f"Referência '{reference_name}' não encontrada entre os candidatos: "
                    f"{list(run_cmds)}"
                )
            ref_label = reference_name
        elif "baseline" in run_cmds:
            ref_label = "baseline"
        else:
            ref_label = next(iter(run_cmds))
        ref_info = compute_command_output_sha256(
            run_cmds[ref_label], perf_n, binary=binary, timeout=timeout
        )
        results[ref_label] = {**ref_info, "matches_reference": True}

    ref_sha256 = ref_info["sha256"]
    mismatches: list[str] = []

    for name, cmd in run_cmds.items():
        if name in results:
            continue
        info = compute_command_output_sha256(cmd, perf_n, binary=binary, timeout=timeout)
        matches = info["sha256"] == ref_sha256
        results[name] = {**info, "matches_reference": matches}
        if not matches:
            mismatches.append(
                f"{name} (sha256={info['sha256'][:16]}..., bytes={info['bytes']} "
                f"!= ref {ref_sha256[:16]}..., bytes={ref_info['bytes']})"
            )

    report = {
        "problema": problema,
        "perf_n": perf_n,
        "mode": "binary" if binary else "text_lf_normalized",
        "reference": ref_label,
        "reference_sha256": ref_sha256,
        "reference_bytes": ref_info["bytes"],
        "all_match": len(mismatches) == 0,
        "mismatches": mismatches,
        "candidates": results,
    }
    return report


def _default_codecarbon_tracker_factory(
    project_name: str,
    country_iso_code: str,
    output_dir: str,
    output_file: str,
):
    from codecarbon import OfflineEmissionsTracker  # type: ignore

    return OfflineEmissionsTracker(
        project_name=project_name,
        country_iso_code=country_iso_code,
        tracking_mode="process",
        output_dir=output_dir,
        output_file=output_file,
        save_to_api=False,
        log_level="error",
    )


def _extract_tracker_metrics(tracker: Any, emissions_kg: float | None, wall_s: float) -> dict[str, float]:
    """Extrai métricas decompostas (CPU/GPU/RAM) do objeto final_emissions_data do CodeCarbon."""
    data = getattr(tracker, "final_emissions_data", None)

    def _get(attr: str, default: float = 0.0) -> float:
        val = getattr(data, attr, None) if data is not None else None
        if val is None:
            return default
        return float(val)

    duration = _get("duration", wall_s)
    if duration <= 0:
        duration = wall_s
    emissions = _get("emissions", float(emissions_kg or 0.0))
    emissions_rate = _get("emissions_rate", (emissions / duration) if duration > 0 else 0.0)
    cpu_energy = _get("cpu_energy", 0.0)
    gpu_energy = _get("gpu_energy", 0.0)
    ram_energy = _get("ram_energy", 0.0)
    energy_consumed = _get("energy_consumed", cpu_energy + gpu_energy + ram_energy)

    return {
        "duration": duration,
        "wall_duration": wall_s,
        "emissions": emissions,
        "emissions_rate": emissions_rate,
        "energy_consumed": energy_consumed,
        "cpu_energy": cpu_energy,
        "gpu_energy": gpu_energy,
        "ram_energy": ram_energy,
        "cpu_power": _get("cpu_power", 0.0),
        "gpu_power": _get("gpu_power", 0.0),
        "ram_power": _get("ram_power", 0.0),
    }


def run_interleaved_measurement(
    problema: str,
    impls: list[CandidateImpl],
    perf_n: str,
    out_dir: str,
    batches: int = 3,
    runs_per_batch: int = 10,
    order: str = "alternate",
    seed: int = 42,
    warmup: int = 1,
    cooldown: float = 2.0,
    batch_cooldown: float = 10.0,
    country_iso_code: str = "BRA",
    prevalidate_suite: str | None = "canonical",
    verify_perf_output: bool = True,
    reference_impl: str | None = None,
    verify_timeout: float = 300.0,
    tracker_factory: Callable[..., Any] | None = None,
    telemetry_fn: Callable[[], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Executa medição intercalada completa e grava CSV decomposto + configuração."""
    os.makedirs(out_dir, exist_ok=True)
    factory = tracker_factory or _default_codecarbon_tracker_factory
    get_telemetry = telemetry_fn or capture_system_telemetry

    # 1) Pré-validação funcional opcional antes de medir
    if prevalidate_suite is not None and problema in vc.VALIDACAO:
        casos = vc.obter_casos(problema, suite=prevalidate_suite)
        tool = vc.VALIDACAO[problema]["tool"]
        for impl in impls:
            with tempfile.TemporaryDirectory() as tmp:
                res = vc.valida_casos(impl.ext, impl.src_path, casos, tool, tmp, problema=problema)
            if res.diff_correto != "sim":
                raise RuntimeError(
                    f"Candidato '{impl.name}' falhou na pré-validação ({prevalidate_suite}): "
                    f"{res.casos_aprovados_str} - {res.motivo_falha}"
                )

    schedule = build_interleaved_schedule(
        [i.name for i in impls],
        batches=batches,
        runs_per_batch=runs_per_batch,
        order=order,
        seed=seed,
    )

    impl_map = {i.name: i for i in impls}
    rows: list[dict[str, Any]] = []
    cc_raw_file = f"codecarbon_raw_{problema}.csv"
    perf_verification: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="clbg_measure_") as workdir:
        build_dir = os.path.join(workdir, "build")
        run_cmds = {
            impl.name: prepare_run_command(impl, problema, build_dir)
            for impl in impls
        }

        # 1.5) Validação exata por SHA-256 no próprio N de desempenho (fora da janela medida)
        if verify_perf_output:
            ref_name: str | None = None
            ref_cmd: list[str] | None = None
            if reference_impl:
                if reference_impl in run_cmds:
                    ref_name = reference_impl
                elif os.path.isfile(reference_impl):
                    ext_ref = os.path.splitext(reference_impl)[1].lstrip(".").lower()
                    ref_cand = CandidateImpl(
                        name="__external_ref__",
                        src_path=os.path.abspath(reference_impl),
                        ext=ext_ref,
                    )
                    ref_name = os.path.basename(reference_impl)
                    ref_cmd = prepare_run_command(ref_cand, problema, build_dir)
                else:
                    raise ValueError(
                        f"--reference-impl inválido: '{reference_impl}' não é nome de "
                        f"candidato ({list(run_cmds)}) nem caminho de arquivo existente."
                    )

            perf_verification = verify_perf_outputs_sha256(
                problema=problema,
                perf_n=perf_n,
                run_cmds=run_cmds,
                reference_name=ref_name,
                reference_cmd=ref_cmd,
                timeout=verify_timeout,
            )
            verif_path = os.path.join(out_dir, f"verificacao_saida_perf_{problema}.json")
            with open(verif_path, "w", encoding="utf-8") as f:
                json.dump(perf_verification, f, indent=2, ensure_ascii=False)
                f.write("\n")
            if not perf_verification["all_match"]:
                raise RuntimeError(
                    f"Divergência de saída (SHA-256) em N={perf_n} para '{problema}' "
                    f"contra referência '{perf_verification['reference']}': "
                    + "; ".join(perf_verification["mismatches"])
                )

        # 2) Warm-up descartado
        for impl in impls:
            for _ in range(warmup):
                proc = subprocess.run(
                    [*run_cmds[impl.name], perf_n],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=PERF_EXEC_TIMEOUT,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Warm-up falhou para '{impl.name}': "
                        f"{proc.stderr.decode(errors='replace').strip()}"
                    )
                if cooldown > 0:
                    sleep_fn(cooldown)

        # 3) Execuções cronometradas intercaladas
        prev_batch = 1
        for idx, entry in enumerate(schedule, start=1):
            if entry.batch != prev_batch:
                if batch_cooldown > 0:
                    sleep_fn(batch_cooldown)
                prev_batch = entry.batch

            telem_before = get_telemetry()
            project_name = f"{problema}/{entry.candidate}/{impl_map[entry.candidate].ext}"
            tracker = factory(
                project_name=project_name,
                country_iso_code=country_iso_code,
                output_dir=out_dir,
                output_file=cc_raw_file,
            )

            saida_path = os.path.join(workdir, f"out_{idx}.bin")
            ts_iso = datetime.datetime.now().isoformat(timespec="seconds")
            t0 = time.perf_counter()
            tracker.start()
            with open(saida_path, "wb") as f_out:
                proc = subprocess.run(
                    [*run_cmds[entry.candidate], perf_n],
                    stdin=subprocess.DEVNULL,
                    stdout=f_out,
                    stderr=subprocess.PIPE,
                    timeout=PERF_EXEC_TIMEOUT,
                )
            emissions_kg = tracker.stop()
            wall_s = time.perf_counter() - t0

            if proc.returncode != 0:
                raise RuntimeError(
                    f"Execução medida falhou para '{entry.candidate}' (lote {entry.batch}): "
                    f"{proc.stderr.decode(errors='replace').strip()}"
                )

            metrics = _extract_tracker_metrics(tracker, emissions_kg, wall_s)
            rows.append(
                {
                    "timestamp": ts_iso,
                    "problema": problema,
                    "perf_n": perf_n,
                    "candidate": entry.candidate,
                    "project_name": project_name,
                    "batch": entry.batch,
                    "order_in_batch": entry.order_in_batch,
                    "run_index": entry.run_index_for_candidate,
                    "duration": metrics["duration"],
                    "wall_duration": metrics["wall_duration"],
                    "energy_consumed": metrics["energy_consumed"],
                    "cpu_energy": metrics["cpu_energy"],
                    "gpu_energy": metrics["gpu_energy"],
                    "ram_energy": metrics["ram_energy"],
                    "cpu_power": metrics["cpu_power"],
                    "gpu_power": metrics["gpu_power"],
                    "ram_power": metrics["ram_power"],
                    "emissions": metrics["emissions"],
                    "emissions_rate": metrics["emissions_rate"],
                    "cpu_temp_c": telem_before["cpu_temp_c"],
                    "gpu_temp_c": telem_before["gpu_temp_c"],
                    "gpu_power_w": telem_before["gpu_power_w"],
                    "gpu_util_pct": telem_before["gpu_util_pct"],
                    "system_cpu_pct": telem_before["system_cpu_pct"],
                }
            )

            if idx < len(schedule) and cooldown > 0:
                sleep_fn(cooldown)

    csv_path = os.path.join(out_dir, f"medicoes_intercaladas_{problema}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    cfg = {
        "problema": problema,
        "perf_n": perf_n,
        "candidates": [{"name": i.name, "src_path": i.src_path, "ext": i.ext} for i in impls],
        "batches": batches,
        "runs_per_batch": runs_per_batch,
        "order": order,
        "seed": seed,
        "warmup": warmup,
        "cooldown_s": cooldown,
        "batch_cooldown_s": batch_cooldown,
        "country_iso_code": country_iso_code,
        "prevalidate_suite": prevalidate_suite,
        "verify_perf_output": verify_perf_output,
        "perf_output_verification": (
            {
                "reference": perf_verification["reference"],
                "reference_sha256": perf_verification["reference_sha256"],
                "reference_bytes": perf_verification["reference_bytes"],
                "mode": perf_verification["mode"],
                "all_match": perf_verification["all_match"],
            }
            if perf_verification is not None
            else None
        ),
        "total_measured_runs": len(rows),
    }
    with open(os.path.join(out_dir, "config_medicao.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
        f.write("\n")

    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True, choices=tuple(DEFAULT_PERF_N))
    parser.add_argument(
        "--impl",
        action="append",
        default=[],
        help="Candidato no formato nome=caminho (passe 2 ou mais vezes, ou combine com --use-official-baseline)",
    )
    parser.add_argument(
        "--use-official-baseline",
        choices=("cpp", "java", "python"),
        default="",
        help=(
            "Inclui automaticamente o baseline humano oficial em baselines-clbg/<problema>/ "
            "para a linguagem indicada como candidato 'baseline'"
        ),
    )
    parser.add_argument("--perf-n", default="", help="Valor de N para medição (padrão oficial CLBG)")
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--runs-per-batch", type=int, default=10)
    parser.add_argument("--order", choices=("alternate", "random"), default="alternate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--batch-cooldown", type=float, default=10.0)
    parser.add_argument("--country", default="BRA")
    parser.add_argument(
        "--prevalidate-suite",
        choices=("all", "canonical", "none"),
        default="canonical",
    )
    parser.add_argument(
        "--verify-perf-output",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Verifica a saída de todos os candidatos por SHA-256 em streaming no próprio N "
            "de desempenho antes das medições de energia (padrão: ativado)"
        ),
    )
    parser.add_argument(
        "--reference-impl",
        default="",
        help=(
            "Nome de um candidato em --impl ou caminho de arquivo externo usado como referência "
            "de SHA-256 em N de desempenho (padrão: 'baseline' se presente, senão o 1º candidato)"
        ),
    )
    parser.add_argument(
        "--verify-timeout",
        type=float,
        default=300.0,
        help="Timeout em segundos para a verificação SHA-256 no N de desempenho (padrão: 300)",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    impls: list[CandidateImpl] = []
    if args.use_official_baseline:
        base_path = vc.get_baseline_path(args.problem, args.use_official_baseline)
        if not os.path.isfile(base_path):
            parser.error(f"Baseline oficial não encontrado: {base_path}")
        impls.append(
            CandidateImpl(
                name="baseline",
                src_path=os.path.abspath(base_path),
                ext=vc.LANG_TO_EXT[args.use_official_baseline],
            )
        )
    impls.extend(parse_impl_spec(s) for s in args.impl)
    if not impls:
        parser.error("Informe ao menos um --impl ou --use-official-baseline")
    perf_n = args.perf_n or DEFAULT_PERF_N[args.problem]

    if args.dry_run:
        schedule = build_interleaved_schedule(
            [i.name for i in impls],
            batches=args.batches,
            runs_per_batch=args.runs_per_batch,
            order=args.order,
            seed=args.seed,
        )
        print("=== Agenda de Medição Intercalada (dry-run) ===")
        print(f"  Problema:        {args.problem} (N={perf_n})")
        print(f"  Candidatos:      {[i.name for i in impls]}")
        print(f"  Lotes x rodadas: {args.batches} x {args.runs_per_batch} ({len(schedule)} medições)")
        print(f"  Ordem / seed:    {args.order} / {args.seed}")
        print(f"  Warmup/cooldown: {args.warmup} / {args.cooldown}s (entre lotes: {args.batch_cooldown}s)")
        print(f"  SHA-256 perf N:  {'sim' if args.verify_perf_output else 'nao'}")
        print(f"  Primeiras 6:     {[(e.batch, e.order_in_batch, e.candidate) for e in schedule[:6]]}")
        return 0

    suite = None if args.prevalidate_suite == "none" else args.prevalidate_suite
    rows = run_interleaved_measurement(
        problema=args.problem,
        impls=impls,
        perf_n=perf_n,
        out_dir=args.out_dir,
        batches=args.batches,
        runs_per_batch=args.runs_per_batch,
        order=args.order,
        seed=args.seed,
        warmup=args.warmup,
        cooldown=args.cooldown,
        batch_cooldown=args.batch_cooldown,
        country_iso_code=args.country,
        prevalidate_suite=suite,
        verify_perf_output=args.verify_perf_output,
        reference_impl=args.reference_impl or None,
        verify_timeout=args.verify_timeout,
    )
    print(f"Medição concluída ({len(rows)} rodadas) -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
