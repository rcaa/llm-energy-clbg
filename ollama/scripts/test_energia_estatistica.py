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


if __name__ == "__main__":
    unittest.main()
