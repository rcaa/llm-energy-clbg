#!/usr/bin/env python3
"""
Testes unitários e de integração para os Itens 9, 10 e 11:
- Item 9: Medição intercalada/randomizada, warm-up, cooldown e telemetria
- Item 10: Decomposição CPU/GPU/RAM + energia de inferência e custo amortizado
- Item 11: Mann-Whitney U, Cliff's delta, Vargha-Delaney A12, bootstrap CI e tabela LaTeX
"""
import csv
import importlib.util
import io
import json
import os
import tempfile
import threading
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import analise_estatistica as ae
import executar_experimento as ee
import medir_energia_intercalado as mei
import validar_codigo as vc


@dataclass
class _FakeEmissionsData:
    duration: float
    emissions: float
    emissions_rate: float
    cpu_energy: float
    gpu_energy: float
    ram_energy: float
    energy_consumed: float
    cpu_power: float = 5.0
    gpu_power: float = 4.0
    ram_power: float = 10.0


class _FakeTracker:
    def __init__(self, project_name: str, scale: float = 1.0):
        self.project_name = project_name
        self.scale = scale
        self.final_emissions_data = None

    def start(self):
        pass

    def stop(self) -> float:
        cpu = 2.0e-6 * self.scale
        gpu = 4.0e-6 * self.scale
        ram = 8.0e-6 * self.scale
        total = cpu + gpu + ram
        dur = 3.0 * self.scale
        co2_kg = 1.5e-6 * self.scale
        self.final_emissions_data = _FakeEmissionsData(
            duration=dur,
            emissions=co2_kg,
            emissions_rate=co2_kg / dur,
            cpu_energy=cpu,
            gpu_energy=gpu,
            ram_energy=ram,
            energy_consumed=total,
        )
        return co2_kg


class TestInterleavedScheduleAndMeasurement(unittest.TestCase):
    def test_alternate_schedule_rotates_start_across_batches(self):
        sched = mei.build_interleaved_schedule(["A", "B"], batches=3, runs_per_batch=2, order="alternate")
        self.assertEqual(len(sched), 12)
        b1 = [e.candidate for e in sched if e.batch == 1]
        b2 = [e.candidate for e in sched if e.batch == 2]
        b3 = [e.candidate for e in sched if e.batch == 3]
        self.assertEqual(b1, ["A", "B", "A", "B"])
        self.assertEqual(b2, ["B", "A", "B", "A"])
        self.assertEqual(b3, ["A", "B", "A", "B"])

    def test_random_schedule_is_balanced_and_deterministic(self):
        s1 = mei.build_interleaved_schedule(["A", "B"], batches=2, runs_per_batch=5, order="random", seed=99)
        s2 = mei.build_interleaved_schedule(["A", "B"], batches=2, runs_per_batch=5, order="random", seed=99)
        self.assertEqual(s1, s2)
        for batch in (1, 2):
            names = [e.candidate for e in s1 if e.batch == batch]
            self.assertEqual(names.count("A"), 5)
            self.assertEqual(names.count("B"), 5)

    def test_parse_impl_spec(self):
        impl = mei.parse_impl_spec("baseline=foo/bar.py")
        self.assertEqual(impl.name, "baseline")
        self.assertEqual(impl.ext, "py")
        self.assertEqual(mei.DEFAULT_PERF_N.get("spectral-norm"), "5500")
        self.assertEqual(mei.DEFAULT_PERF_N.get("fannkuch-redux"), "12")
        req_path = os.path.join(os.path.dirname(vc.BASE_DIR), "requirements.txt")
        self.assertTrue(os.path.isfile(req_path), f"requirements.txt ausente: {req_path}")
        with open(req_path, encoding="utf-8") as f:
            req_lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        self.assertIn("codecarbon==3.3.3", req_lines)
        with self.assertRaises(ValueError):
            mei.parse_impl_spec("invalid_no_equals")
        with self.assertRaises(ValueError):
            mei.parse_impl_spec("bad=file.rs")

    def test_interleaved_measurement_e2e_and_stats_pipeline(self):
        base_src = os.path.join(
            vc.BASE_DIR, "scripts", "metricas-codigo", "pidigits_baseline_clbg_python", "pidigits_baseline.py"
        )
        slm_src = os.path.join(
            vc.BASE_DIR, "codigo-final", "pidigits", "codegemma-7b", "cot", "temp_0", "pidigits.py"
        )
        if not (os.path.isfile(base_src) and os.path.isfile(slm_src)):
            self.skipTest("Artefatos reais de pidigits não disponíveis")

        sleeps: list[float] = []

        def fake_factory(project_name, country_iso_code, output_dir, output_file):
            scale = 1.3 if "slm" in project_name else 1.0
            return _FakeTracker(project_name, scale=scale)

        def fake_telemetry():
            return {
                "cpu_temp_c": 61.5,
                "gpu_temp_c": 44.0,
                "gpu_power_w": 5.2,
                "gpu_util_pct": 2.0,
                "system_cpu_pct": 3.5,
            }

        with tempfile.TemporaryDirectory() as tmp:
            rows = mei.run_interleaved_measurement(
                problema="pidigits",
                impls=[
                    mei.CandidateImpl("baseline", base_src, "py"),
                    mei.CandidateImpl("slm", slm_src, "py"),
                ],
                perf_n="30",
                out_dir=tmp,
                batches=2,
                runs_per_batch=3,
                order="alternate",
                warmup=1,
                cooldown=0.5,
                batch_cooldown=2.0,
                prevalidate_suite="canonical",
                tracker_factory=fake_factory,
                telemetry_fn=fake_telemetry,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(len(rows), 12)
            # 2 warmups (0.5s cada) + 11 cooldowns entre 12 rodadas + 1 batch_cooldown (2.0s)
            self.assertIn(2.0, sleeps)
            self.assertEqual(rows[0]["cpu_temp_c"], 61.5)
            self.assertGreater(rows[0]["cpu_energy"], 0)
            self.assertGreater(rows[0]["gpu_energy"], 0)
            self.assertGreater(rows[0]["ram_energy"], 0)

            verif_path = os.path.join(tmp, "verificacao_saida_perf_pidigits.json")
            self.assertTrue(os.path.isfile(verif_path))
            with open(verif_path, encoding="utf-8") as f:
                verif = json.load(f)
            self.assertTrue(verif["all_match"])
            self.assertEqual(verif["reference"], "baseline")

            interleaved_csv = os.path.join(tmp, "medicoes_intercaladas_pidigits.csv")
            stats_csv = os.path.join(tmp, "stats.csv")
            latex_tex = os.path.join(tmp, "stats.tex")
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                rc = ae.main([
                    "--interleaved-csv", interleaved_csv,
                    "--baseline-name", "baseline",
                    "--candidate-name", "slm",
                    "--n-boot", "200",
                    "--csv-out", stats_csv,
                    "--latex-out", latex_tex,
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(stats_csv))
            with open(latex_tex, encoding="utf-8") as f:
                tex = f.read()
            self.assertIn(r"\toprule", tex)
            self.assertIn("CPU energy (kWh)", tex)

    def test_perf_sha256_streaming_crlf_binary_and_mismatch_abort(self):
        import hashlib
        import shutil
        import sys

        # 1) Testa normalização CRLF -> LF na fronteira exata de chunks pequenos (chunk_size=3)
        crlf_cmd = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ab\\r\\ncd\\r\\n')"]
        lf_cmd = [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'ab\\ncd\\n')"]
        h_crlf = mei.compute_command_output_sha256(crlf_cmd, "0", binary=False, chunk_size=3)
        h_lf = mei.compute_command_output_sha256(lf_cmd, "0", binary=False, chunk_size=3)
        self.assertEqual(h_crlf["sha256"], h_lf["sha256"])
        self.assertEqual(h_crlf["sha256"], hashlib.sha256(b"ab\ncd\n").hexdigest())
        # Em modo binário (cmp), CRLF e LF devem produzir hashes distintos
        h_bin_crlf = mei.compute_command_output_sha256(crlf_cmd, "0", binary=True, chunk_size=3)
        h_bin_lf = mei.compute_command_output_sha256(lf_cmd, "0", binary=True, chunk_size=3)
        self.assertNotEqual(h_bin_crlf["sha256"], h_bin_lf["sha256"])

        # 2) Testa paridade cross-language por SHA-256 em mandelbrot (binário) e spectral-norm (texto)
        if shutil.which("g++"):
            with tempfile.TemporaryDirectory() as tmp:
                for prob, test_n in (("mandelbrot", "64"), ("spectral-norm", "50")):
                    cmds = {
                        "baseline": mei.prepare_run_command(
                            mei.CandidateImpl("baseline", vc.get_baseline_path(prob, "cpp"), "cpp"),
                            prob,
                            os.path.join(tmp, f"build_{prob}_cpp"),
                        ),
                        "py_baseline": mei.prepare_run_command(
                            mei.CandidateImpl("py_baseline", vc.get_baseline_path(prob, "python"), "py"),
                            prob,
                            os.path.join(tmp, f"build_{prob}_py"),
                        ),
                    }
                    rep = mei.verify_perf_outputs_sha256(prob, test_n, cmds)
                    self.assertTrue(rep["all_match"], f"Divergência SHA-256 em {prob}: {rep}")

        # 3) Candidato que passa na pré-validação (N=1,10,100), mas falha no N de desempenho (N=120):
        #    run_interleaved_measurement deve abortar ANTES de chamar o tracker de energia!
        tracker_calls = 0

        def counting_factory(project_name, country_iso_code, output_dir, output_file):
            nonlocal tracker_calls
            tracker_calls += 1
            return _FakeTracker(project_name)

        with tempfile.TemporaryDirectory() as tmp:
            base_py = vc.get_baseline_path("spectral-norm", "python")
            with open(base_py, encoding="utf-8") as f:
                good_src = f.read()
            bad_at_perf_n = os.path.join(tmp, "bad_perf.py")
            with open(bad_at_perf_n, "w", encoding="utf-8") as f:
                f.write(
                    "import sys\n"
                    "if int(sys.argv[1]) > 100:\n"
                    "    print('0.000000000')\n"
                    "    raise SystemExit(0)\n"
                    + good_src
                )

            out_dir = os.path.join(tmp, "meas_out")
            with self.assertRaises(RuntimeError) as ctx:
                mei.run_interleaved_measurement(
                    problema="spectral-norm",
                    impls=[
                        mei.CandidateImpl("baseline", base_py, "py"),
                        mei.CandidateImpl("buggy_perf", bad_at_perf_n, "py"),
                    ],
                    perf_n="120",
                    out_dir=out_dir,
                    batches=1,
                    runs_per_batch=1,
                    warmup=0,
                    cooldown=0,
                    prevalidate_suite="all",
                    verify_perf_output=True,
                    tracker_factory=counting_factory,
                    sleep_fn=lambda _: None,
                )
            self.assertIn("Divergência de saída (SHA-256)", str(ctx.exception))
            self.assertEqual(tracker_calls, 0)
            with open(os.path.join(out_dir, "verificacao_saida_perf_spectral-norm.json"), encoding="utf-8") as f:
                verif = json.load(f)
            self.assertFalse(verif["all_match"])
            self.assertFalse(verif["candidates"]["buggy_perf"]["matches_reference"])

        # 4) Testa CLI --use-official-baseline + --dry-run
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            rc = mei.main([
                "--problem", "spectral-norm",
                "--use-official-baseline", "python",
                "--impl", f"cand={vc.get_baseline_path('spectral-norm', 'python')}",
                "--out-dir", "unused_dry_run",
                "--dry-run",
            ])
        self.assertEqual(rc, 0)
        self.assertIn("['baseline', 'cand']", stdout.getvalue())
        self.assertIn("SHA-256 perf N:  sim", stdout.getvalue())

    def test_medir_aprovados_experimento_isolates_perf_failure_and_resumes(self):
        import medir_aprovados_experimento as mae

        with tempfile.TemporaryDirectory() as tmp:
            exp_dir = os.path.join(tmp, "exp")
            os.makedirs(exp_dir, exist_ok=True)
            base_py = vc.get_baseline_path("spectral-norm", "python")
            with open(base_py, encoding="utf-8") as f:
                good_src = f.read()

            good_path = os.path.join(exp_dir, "artifacts", "good.py")
            bad_path = os.path.join(exp_dir, "artifacts", "bad.py")
            os.makedirs(os.path.dirname(good_path), exist_ok=True)
            with open(good_path, "w", encoding="utf-8") as f:
                f.write(good_src)
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write(
                    "import sys\n"
                    "if int(sys.argv[1]) > 100:\n"
                    "    print('0.000000000')\n"
                    "    raise SystemExit(0)\n"
                    + good_src
                )

            with open(os.path.join(exp_dir, "resultados_detalhados.csv"), "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "mode", "problema", "prompt_source", "code_model",
                        "estrategia", "temperatura", "linguagem", "sample",
                        "attempt", "diff_correto", "code_path",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "mode": "direct", "problema": "spectral-norm", "prompt_source": "direct-guide",
                    "code_model": "codegemma-7b", "estrategia": "cot", "temperatura": "0",
                    "linguagem": "python", "sample": "0", "attempt": "0",
                    "diff_correto": "sim", "code_path": "artifacts/good.py",
                })
                writer.writerow({
                    "mode": "direct", "problema": "spectral-norm", "prompt_source": "direct-guide",
                    "code_model": "llama3.1-8b", "estrategia": "cot", "temperatura": "0",
                    "linguagem": "python", "sample": "0", "attempt": "0",
                    "diff_correto": "sim", "code_path": "artifacts/bad.py",
                })

            summary = mae.run_measurements_for_experiment(
                exp_dir=exp_dir,
                batches=1,
                runs_per_batch=3,
                warmup=0,
                cooldown=0,
                batch_cooldown=0,
                perf_n_overrides={"spectral-norm": "120"},
                tracker_factory=lambda project_name, **kw: _FakeTracker(project_name),
                telemetry_fn=lambda: {
                    "cpu_temp_c": 50.0, "gpu_temp_c": 40.0, "gpu_power_w": 3.0,
                    "gpu_util_pct": 1.0, "system_cpu_pct": 2.0,
                },
                sleep_fn=lambda _: None,
            )
            self.assertEqual(len(summary["groups_measured"]), 1)
            self.assertEqual(len(summary["perf_verification_failures"]), 1)
            self.assertIn("llama3.1-8b", summary["perf_verification_failures"][0]["candidate"])

            # Segunda chamada com resume=True deve pular o grupo já concluído
            summary2 = mae.run_measurements_for_experiment(
                exp_dir=exp_dir,
                batches=1,
                runs_per_batch=3,
                resume=True,
                perf_n_overrides={"spectral-norm": "120"},
            )
            self.assertEqual(summary2["groups_skipped_resume"], ["spectral-norm/python"])

            # Verifica resolução de N calibrado para Python vs N oficial CLBG
            self.assertEqual(mae.resolve_perf_n("fannkuch-redux", "python", True), ("10", "python_calibrated"))
            self.assertEqual(mae.resolve_perf_n("fannkuch-redux", "cpp", True), ("12", "official_clbg"))
            self.assertEqual(mae.resolve_perf_n("pidigits", "python", True), ("10000", "official_clbg"))
            self.assertEqual(mae.resolve_perf_n("spectral-norm", "python", False), ("5500", "official_clbg"))

            # Verifica blindagem: erro no baseline de 1 grupo é registrado sem abortar os demais
            with patch.object(mae.mei, "compute_command_output_sha256", side_effect=RuntimeError("timeout simulado")):
                summary_err = mae.run_measurements_for_experiment(
                    exp_dir=exp_dir,
                    out_root=os.path.join(tmp, "med_err"),
                    batches=1,
                    runs_per_batch=1,
                    resume=False,
                    perf_n_overrides={"spectral-norm": "120"},
                    tracker_factory=lambda project_name, **kw: _FakeTracker(project_name),
                    sleep_fn=lambda _: None,
                )
            self.assertEqual(len(summary_err["group_errors"]), 1)
            self.assertEqual(summary_err["group_errors"][0]["stage"], "baseline_perf_verification")


class TestEnergyDecompositionAndInferenceTracking(unittest.TestCase):
    def test_resumo_medicoes_decomposes_cpu_gpu_ram_on_real_csv(self):
        mod_path = os.path.join(vc.BASE_DIR, "scripts", "metricas-codigo", "resumo_medicoes.py")
        spec = importlib.util.spec_from_file_location("resumo_medicoes", mod_path)
        assert spec and spec.loader
        rm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rm)

        real_csv = os.path.join(
            vc.BASE_DIR, "resultados", "pidigits_baseline_clbg_python", "emissoes_pidigits.csv"
        )
        if not os.path.isfile(real_csv):
            self.skipTest("CSV real do baseline não encontrado")

        projeto, rows = rm.gerar_resumo_csv(real_csv)
        self.assertIn("CLBG-baseline", projeto)
        self.assertEqual(len(rows), 32)  # 30 rodadas + Total + Média
        total = rows[-2]
        self.assertAlmostEqual(
            total["CPU (kWh)"] + total["GPU (kWh)"] + total["RAM (kWh)"],
            total["Energia (kWh)"],
            places=8,
        )

    def test_inference_energy_and_amortized_cost_in_executar_experimento(self):
        # Testa cálculo de energia total e custo amortizado (com c_final > 0 e c_final == 0)
        rows = [
            {
                "mode": "direct", "problema": "pidigits", "prompt_source": "direct-guide",
                "code_model": "codegemma-7b", "estrategia": "cot", "temperatura": "0.7",
                "linguagem": "python", "sample": 0, "attempt": 0, "seed": 42,
                "repaired_from": "", "extraction_status": "ok", "extraction_method": "fenced_lang_match",
                "compilou": "sim(sintaxe)", "executou": "sim", "diff_correto": "nao",
                "failure_category": "wrong_output", "casos_aprovados": "2/3", "casos_falhos": "N=27",
                "motivo_falha": "falha", "prompt_eval_count": 100, "eval_count": 50, "total_duration_ns": 10,
                "inference_energy_kwh": 0.002, "inference_cpu_energy_kwh": 0.0005,
                "inference_gpu_energy_kwh": 0.001, "inference_ram_energy_kwh": 0.0005,
                "inference_emissions_g": 0.2,
            },
            {
                "mode": "direct", "problema": "pidigits", "prompt_source": "direct-guide",
                "code_model": "codegemma-7b", "estrategia": "cot", "temperatura": "0.7",
                "linguagem": "python", "sample": 1, "attempt": 0, "seed": 43,
                "repaired_from": "", "extraction_status": "ok", "extraction_method": "fenced_lang_match",
                "compilou": "sim(sintaxe)", "executou": "sim", "diff_correto": "sim",
                "failure_category": "none", "casos_aprovados": "3/3", "casos_falhos": "",
                "motivo_falha": "", "prompt_eval_count": 100, "eval_count": 50, "total_duration_ns": 10,
                "inference_energy_kwh": 0.003, "inference_cpu_energy_kwh": 0.001,
                "inference_gpu_energy_kwh": 0.0015, "inference_ram_energy_kwh": 0.0005,
                "inference_emissions_g": 0.3,
            },
            # Segundo modelo sem nenhuma solução correta -> amortizado = "inf"
            {
                "mode": "direct", "problema": "pidigits", "prompt_source": "direct-guide",
                "code_model": "llama3.1-8b", "estrategia": "cot", "temperatura": "0.7",
                "linguagem": "python", "sample": 0, "attempt": 0, "seed": 42,
                "repaired_from": "", "extraction_status": "no_code_found", "extraction_method": "none",
                "compilou": "nao", "executou": "-", "diff_correto": "-",
                "failure_category": "extraction", "casos_aprovados": "0/3", "casos_falhos": "",
                "motivo_falha": "erro", "prompt_eval_count": 100, "eval_count": 50, "total_duration_ns": 10,
                "inference_energy_kwh": 0.004, "inference_cpu_energy_kwh": 0.001,
                "inference_gpu_energy_kwh": 0.002, "inference_ram_energy_kwh": 0.001,
                "inference_emissions_g": 0.4,
            },
        ]
        _task_sum, mat_sum = ee.summarize_experiment(rows)
        by_model = {r["code_model"]: r for r in mat_sum}
        self.assertAlmostEqual(by_model["codegemma-7b"]["total_inference_energy_kwh"], 0.005)
        self.assertAlmostEqual(by_model["codegemma-7b"]["amortized_kwh_per_correct"], 0.005)
        self.assertAlmostEqual(by_model["codegemma-7b"]["amortized_co2_g_per_correct"], 0.5)
        self.assertEqual(by_model["llama3.1-8b"]["amortized_kwh_per_correct"], "inf")
        self.assertEqual(by_model["llama3.1-8b"]["amortized_co2_g_per_correct"], "inf")


class TestStatisticalAnalysis(unittest.TestCase):
    def test_mann_whitney_cliffs_delta_and_a12_properties(self):
        base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        cand = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]

        u, z, p = ae.mann_whitney_u(cand, base)
        self.assertEqual(u, 100.0)
        self.assertGreater(z, 0)
        self.assertLess(p, 0.001)

        delta, mag = ae.cliffs_delta(cand, base)
        a12 = ae.vargha_delaney_a12(cand, base)
        self.assertEqual(delta, 1.0)
        self.assertEqual(mag, "large")
        self.assertEqual(a12, 1.0)
        self.assertAlmostEqual(a12, (delta + 1.0) / 2.0)

        # Amostras idênticas -> p=1.0, delta=0.0, A12=0.5
        _, _, p_eq = ae.mann_whitney_u(base, base)
        d_eq, mag_eq = ae.cliffs_delta(base, base)
        a12_eq = ae.vargha_delaney_a12(base, base)
        self.assertEqual(p_eq, 1.0)
        self.assertEqual(d_eq, 0.0)
        self.assertEqual(mag_eq, "negligible")
        self.assertEqual(a12_eq, 0.5)

    def test_real_pidigits_30_runs_statistical_analysis(self):
        base_csv = os.path.join(
            vc.BASE_DIR, "resultados", "pidigits_baseline_clbg_python", "emissoes_pidigits.csv"
        )
        cand_csv = os.path.join(
            vc.BASE_DIR, "resultados", "pidigits_codegemma-7b_cot_0_python", "emissoes_pidigits.csv"
        )
        if not (os.path.isfile(base_csv) and os.path.isfile(cand_csv)):
            self.skipTest("CSVs reais de pidigits não encontrados")

        with tempfile.TemporaryDirectory() as tmp:
            csv_out = os.path.join(tmp, "stats_pidigits.csv")
            tex_out = os.path.join(tmp, "stats_pidigits.tex")
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                rc = ae.main([
                    "--baseline-csv", base_csv,
                    "--candidate-csv", cand_csv,
                    "--baseline-label", "CLBG reference",
                    "--candidate-label", "codegemma:7b",
                    "--n-boot", "1000",
                    "--csv-out", csv_out,
                    "--latex-out", tex_out,
                ])
            self.assertEqual(rc, 0)

            with open(csv_out, encoding="utf-8") as f:
                rows = {r["metric_col"]: r for r in csv.DictReader(f)}

            self.assertEqual(
                set(rows.keys()),
                {"duration", "energy_consumed", "cpu_energy", "gpu_energy", "ram_energy", "emissions", "emissions_rate"},
            )
            # Sem sobreposição entre as 30 rodadas de duração e emissões -> Cliff's d = +1.0, A12 = 1.0, p < 0.0001
            self.assertAlmostEqual(float(rows["duration"]["cliffs_delta"]), 1.0)
            self.assertAlmostEqual(float(rows["duration"]["vargha_delaney_a12"]), 1.0)
            self.assertLess(float(rows["duration"]["p_value"]), 1e-4)
            self.assertAlmostEqual(float(rows["emissions"]["cliffs_delta"]), 1.0)
            self.assertLess(float(rows["emissions"]["p_value"]), 1e-4)

    def test_render_latex_table_escapes_underscores(self):
        tex = ae.render_latex_table(
            comparisons=[],
            baseline_label="baseline_clbg",
            candidate_label="direct__direct-guide__qwen2.5-coder-7b__cot__t0__s0_a0",
            caption="binary-trees_cpp: baseline vs direct__s0_a0 (100%)",
            label="tab:binary_trees_test",
        )
        self.assertIn(r"\textbf{baseline\_clbg (Med/IQR)}", tex)
        self.assertIn(r"direct\_\_direct-guide\_\_qwen2.5-coder-7b\_\_cot\_\_t0\_\_s0\_a0", tex)
        self.assertIn(r"binary-trees\_cpp: baseline vs direct\_\_s0\_a0 (100\%)", tex)
        # \label{} nao deve ter underscores escapados
        self.assertIn(r"\label{tab:binary_trees_test}", tex)


if __name__ == "__main__":
    unittest.main()
