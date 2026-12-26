#!/usr/bin/env python3
"""Testes de integridade para o gerador de gráficos e artefatos qualitativos do artigo."""
from __future__ import annotations

import json
import os
import sys
import unittest

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import gerar_graficos_artigo as gga

EXP_DIR = os.path.join(
    os.path.dirname(SCRIPTS_DIR),
    "experimentos",
    "coleta_completa_20261223",
)
FIG_DIR = os.path.join(EXP_DIR, "figuras")

EXPECTED_FIG_STEMS = [
    "fig1_pipeline_funnel_modes",
    "fig2_correctness_heatmap_models",
    "fig3_energy_time_forest",
    "fig4_stage2_distributions_energy_decomp",
    "fig5_inference_hardware_energy",
    "fig6_lifecycle_breakeven",
]


class TestGerarGraficosArtigo(unittest.TestCase):
    def test_stage1_and_stage2_loaders_match_experiment_counts(self):
        df_att, samples = gga.load_stage1_data(EXP_DIR)
        self.assertEqual(len(df_att), 4940)
        self.assertEqual(len(samples), 1660)
        d_samp = samples[samples["mode"] == "direct"]
        c_samp = samples[samples["mode"] == "crossed"]
        self.assertEqual(len(d_samp), 864)
        self.assertEqual(len(c_samp), 796)
        self.assertEqual(int(d_samp["pass_ok_final"].sum()), 22)
        self.assertEqual(int(d_samp["recovered"].sum()), 5)
        self.assertEqual(int(c_samp["pass_ok_final"].sum()), 0)

        st2, runs = gga.load_stage2_summary(EXP_DIR)
        self.assertEqual(st2["group"].nunique(), 9)
        self.assertEqual(len(st2), 17)
        # Cada um dos 17 candidatos únicos deve ter causa raiz qualitativa mapeada
        self.assertTrue((st2["root_cause"].str.len() > 0).all())
        self.assertGreaterEqual(len(runs), 780)

    def test_generated_figures_and_qualitative_report_exist(self):
        self.assertTrue(os.path.isfile(os.path.join(EXP_DIR, "analise_qualitativa.md")))
        summary_path = os.path.join(FIG_DIR, "resumo_metricas_artigo.json")
        self.assertTrue(os.path.isfile(summary_path))
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["stage1"]["direct_passed_final"], 22)
        self.assertEqual(summary["stage2"]["unique_candidates_measured"], 17)
        self.assertEqual(summary["stage2"]["slm_better_count"], 5)
        self.assertEqual(summary["stage2"]["tie_count"], 4)
        self.assertEqual(summary["stage2"]["slm_worse_count"], 8)

        for stem in EXPECTED_FIG_STEMS:
            for ext in ("pdf", "png"):
                p = os.path.join(FIG_DIR, f"{stem}.{ext}")
                self.assertTrue(os.path.isfile(p), f"Figura ausente: {p}")
                self.assertGreater(os.path.getsize(p), 5000, f"Figura muito pequena/vazia: {p}")


if __name__ == "__main__":
    unittest.main()
