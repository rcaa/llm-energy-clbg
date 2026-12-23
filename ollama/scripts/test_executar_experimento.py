#!/usr/bin/env python3
"""
Testes unitários e de integração ponta a ponta para:
- Item 4: Matriz cruzada completa (--mode crossed) + baseline direto 1 estágio (--mode direct)
- Item 5: Controle de estocasticidade (options.seed determinístico) + pass@k (Chen et al., 2021)
- Item 8: Feedback iterativo / repair loop (--max-repairs)
"""
import csv
import io
import json
import math
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import executar_experimento as ee
import extrair_codigo as ec
import validar_codigo as vc

SPEC_COMPLIANT_PIDIGITS = (
    "```python\n"
    "import sys\n"
    "n = int(sys.argv[1])\n"
    "q, r, t, k = 1, 0, 1, 0\n"
    "i = 0\n"
    "buf = []\n"
    "while i < n:\n"
    "    k += 1; k2 = 2 * k + 1\n"
    "    r = (r + 2 * q) * k2; t *= k2; q *= k\n"
    "    if q > r: continue\n"
    "    d = (q * 3 + r) // t\n"
    "    if d != (q * 4 + r) // t: continue\n"
    "    buf.append(str(d)); i += 1\n"
    "    if len(buf) == 10:\n"
    "        print(f\"{''.join(buf)}\\t:{i}\"); buf = []\n"
    "    q *= 10; r = (r - t * d) * 10\n"
    "if buf:\n"
    "    print(f\"{''.join(buf):<10}\\t:{i}\")\n"
    "```\n"
)

# Passa N=30 e N=100, mas falha N=27 (sem padding na última linha)
NO_PADDING_PIDIGITS = (
    "```python\n"
    "import sys\n"
    "n = int(sys.argv[1])\n"
    "q, r, t, k = 1, 0, 1, 0\n"
    "i = 0\n"
    "buf = []\n"
    "while i < n:\n"
    "    k += 1; k2 = 2 * k + 1\n"
    "    r = (r + 2 * q) * k2; t *= k2; q *= k\n"
    "    if q > r: continue\n"
    "    d = (q * 3 + r) // t\n"
    "    if d != (q * 4 + r) // t: continue\n"
    "    buf.append(str(d)); i += 1\n"
    "    if len(buf) == 10:\n"
    "        print(f\"{''.join(buf)}\\t:{i}\"); buf = []\n"
    "    q *= 10; r = (r - t * d) * 10\n"
    "if buf:\n"
    "    print(f\"{''.join(buf)}\\t:{i}\")\n"
    "```\n"
)


class TestPassAtKAndSeeds(unittest.TestCase):
    def test_pass_at_k_analytical_values(self):
        self.assertEqual(ee.pass_at_k(5, 0, 1), 0.0)
        self.assertEqual(ee.pass_at_k(5, 5, 1), 1.0)
        self.assertEqual(ee.pass_at_k(5, 3, 3), 1.0)  # n - c = 2 < k = 3
        self.assertAlmostEqual(ee.pass_at_k(5, 1, 1), 0.2)
        self.assertAlmostEqual(ee.pass_at_k(5, 1, 2), 0.4)
        self.assertAlmostEqual(ee.pass_at_k(5, 2, 2), 0.7)
        expected = 1.0 - math.comb(8, 5) / math.comb(10, 5)
        self.assertAlmostEqual(ee.pass_at_k(10, 2, 5), expected)

    def test_pass_at_k_invalid_inputs(self):
        for args in ((0, 0, 1), (5, -1, 1), (5, 6, 1), (5, 1, 0), (5, 1, 6)):
            with self.assertRaises(ValueError):
                ee.pass_at_k(*args)

    def test_compute_seed_is_deterministic_and_distinct(self):
        seeds = {
            ee.compute_seed(42, s, a)
            for s in range(5)
            for a in range(3)
        }
        self.assertEqual(len(seeds), 15)
        self.assertEqual(ee.compute_seed(42, 0, 0), 42)
        self.assertEqual(ee.compute_seed(42, 2, 0), 44)

    def test_build_request_includes_seed_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "prompt.txt")
            with open(p, "w", encoding="utf-8") as f:
                f.write("### Prompt Structure\nSolve pidigits.\n")
            stdout = io.StringIO()
            with patch("sys.stdout", stdout):
                rc = ec.main([
                    "build-request",
                    "--model", "codegemma-7b-temp07",
                    "--lang", "python",
                    "--prompt-file", p,
                    "--seed", "1234",
                ])
            self.assertEqual(rc, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["options"], {"seed": 1234})


class TestDirectPromptAndFactorialPlan(unittest.TestCase):
    def test_prepare_direct_prompt_on_real_meta_prompts(self):
        cases = [
            ("meta-prompts/pidigits/cot-python.txt", "python", "cot"),
            ("meta-prompts/binary-trees/fewshot-python.txt", "python", "fewshot"),
        ]
        for prob in ("spectral-norm", "fannkuch-redux"):
            for strat in ("cot", "fewshot"):
                for lang in ("cpp", "java", "python"):
                    cases.append((f"meta-prompts/{prob}/{strat}-{lang}.txt", lang, strat))

        display = {"cpp": "C++", "java": "Java", "python": "Python"}
        for rel, lang, strat in cases:
            path = os.path.join(vc.BASE_DIR, rel)
            self.assertTrue(os.path.isfile(path), f"Meta-prompt ausente: {path}")
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            sys_p, user_p = ec.prepare_direct_prompt(raw, lang, strategy=strat)
            self.assertIn(display[lang], sys_p)
            self.assertNotIn("You will generate a prompt", user_p)
            self.assertNotIn(f"Do not generate {display[lang]} code", user_p)
            self.assertNotIn("### Prompt Structure", user_p)
            self.assertIn("Output format:", user_p)
            self.assertIn("Output Instructions:", user_p)
            if strat == "fewshot":
                self.assertIn("Example code", user_p)

    def test_experiment_plan_counts_paired_crossed_direct_all(self):
        common = dict(
            base_dir=vc.BASE_DIR,
            problems=ee.DEFAULT_PROBLEMS,
            prompt_models=ee.DEFAULT_PROMPT_MODELS,
            code_models=ee.DEFAULT_CODE_MODELS,
            strategies=ee.DEFAULT_STRATEGIES,
            temps=ee.DEFAULT_TEMPS,
            languages=ee.DEFAULT_LANGUAGES,
            samples_temp0=1,
            samples_temp07=5,
        )
        paired = ee.build_experiment_plan(mode="paired", **common)
        crossed = ee.build_experiment_plan(mode="crossed", **common)
        direct = ee.build_experiment_plan(mode="direct", **common)
        all_tasks = ee.build_experiment_plan(mode="all", **common)

        # 71 prompts aprovados no repositório; cruzamento completo = 71 * 4 = 284
        self.assertEqual(len(paired), 71)
        self.assertEqual(len(crossed), 71 * 4)
        # 6 problemas * 2 estratégias * 3 linguagens * 2 temps * 4 modelos de código = 288
        self.assertEqual(len(direct), 288)
        self.assertEqual(len(all_tasks), len(crossed) + len(direct))

    def test_group_by_model_eliminates_model_thrashing(self):
        common = dict(
            base_dir=vc.BASE_DIR,
            mode="all",
            problems=ee.DEFAULT_PROBLEMS,
            prompt_models=ee.DEFAULT_PROMPT_MODELS,
            code_models=ee.DEFAULT_CODE_MODELS,
            strategies=ee.DEFAULT_STRATEGIES,
            temps=ee.DEFAULT_TEMPS,
            languages=ee.DEFAULT_LANGUAGES,
            samples_temp0=1,
            samples_temp07=5,
        )
        grouped = ee.build_experiment_plan(group_by_model=True, **common)
        ungrouped = ee.build_experiment_plan(group_by_model=False, **common)

        # Mesmo conjunto exato de tarefas
        self.assertEqual(len(grouped), len(ungrouped))
        self.assertEqual(set(grouped), set(ungrouped))

        unique_models = {t.ollama_model_name for t in grouped}
        # Com agrupamento: exatamente (n_modelos - 1) trocas (cada modelo entra 1 única vez)
        self.assertEqual(ee.count_model_switches(grouped), len(unique_models) - 1)
        # Sem agrupamento: centenas de trocas de modelo na VRAM
        self.assertGreater(ee.count_model_switches(ungrouped), 200)

        # Verifica contiguidade estrita: nenhum modelo reaparece após sair de foco
        seen: set[str] = set()
        prev = None
        for t in grouped:
            cur = t.ollama_model_name
            if cur != prev:
                self.assertNotIn(cur, seen, f"Modelo {cur} fragmentado fora de ordem")
                seen.add(cur)
                prev = cur

    def test_dry_run_cli(self):
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            rc = ee.main(["--mode", "all", "--max-repairs", "2", "--dry-run"])
        self.assertEqual(rc, 0)
        out = stdout.getvalue()
        self.assertIn("Tarefas totais:      572", out)
        self.assertIn("Max repairs/amostra: 2", out)
        self.assertIn("Agrupar por modelo:  sim (7 troca(s) de modelo)", out)

        stdout_no_grp = io.StringIO()
        with patch("sys.stdout", stdout_no_grp):
            rc2 = ee.main(["--mode", "all", "--no-group-by-model", "--dry-run"])
        self.assertEqual(rc2, 0)
        self.assertIn("Agrupar por modelo:  nao", stdout_no_grp.getvalue())


class TestRepairLoopAndEndToEnd(unittest.TestCase):
    def test_build_repair_prompt_and_feedback_categories(self):
        val = vc.ValidationSummary(
            compilou="nao",
            executou="-",
            diff_correto="-",
            motivo_falha="SyntaxError: invalid syntax",
            casos_aprovados=0,
            casos_total=3,
            casos_falhos=[],
        )
        self.assertEqual(ee.classify_failure("no_code_found", val), "extraction")
        self.assertEqual(ee.classify_failure("ok", val), "compilation")

        fb = ee.build_diagnostic_feedback("compilation", val, "python")
        self.assertIn("Failure category: compilation", fb)
        self.assertIn("SyntaxError", fb)

        sys_p, user_p = ec.build_repair_prompt("Original task", "def broken(", fb, "python", attempt=1)
        self.assertIn("debugging", sys_p)
        self.assertIn("Repair Iteration 1", user_p)
        self.assertIn("def broken(", user_p)
        self.assertIn("SyntaxError", user_p)

    def test_full_e2e_crossed_direct_passk_and_repair_loop(self):
        """
        Exercita em conjunto:
        - Matriz cruzada (2 prompt models x 2 code models) + baseline direct
        - 3 amostras com seeds determinísticos (base_seed=100)
        - Repair loop (--max-repairs 2) recuperando falhas de extração, sintaxe e padding N=27
        - Cálculo exato de pass@1 e pass@3 (inicial vs final) e matriz consolidada
        """
        received_requests: list[dict] = []

        class MockOllamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({
                        "models": [
                            {"name": "codegemma-7b-temp07:latest"},
                            {"name": "qwen2.5-coder-3b-temp07:latest"},
                        ]
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if self.path != "/api/generate":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                received_requests.append(payload)

                seed = payload["options"]["seed"]
                prompt_txt = payload["prompt"]

                # Sample 0 (base_seed=100):
                #   attempt 0 (seed 100) -> prosa pura (falha extração)
                #   attempt 1 (seed 1101) -> erro de sintaxe (falha compilação)
                #   attempt 2 (seed 1102) -> código válido 3/3!
                if seed == 100:
                    resp_text = "**Plan**: First think carefully about digits of pi."
                elif seed == 1101:
                    assert "Failure category: extraction" in prompt_txt
                    resp_text = "```python\ndef broken(:\n    pass\n```\n"
                elif seed == 1102:
                    assert "Failure category: compilation" in prompt_txt
                    resp_text = SPEC_COMPLIANT_PIDIGITS
                # Sample 1 (base_seed=101):
                #   attempt 0 (seed 101) -> sem padding em N=27 (falha wrong_output 2/3)
                #   attempt 1 (seed 2101) -> corrigido após ver diff/feedback -> 3/3!
                elif seed == 101:
                    resp_text = NO_PADDING_PIDIGITS
                elif seed == 2101:
                    assert "Failure category: wrong_output" in prompt_txt
                    assert "N=27" in prompt_txt
                    resp_text = SPEC_COMPLIANT_PIDIGITS
                # Sample 2 (base_seed=102):
                #   attempt 0 (seed 102) -> correto de primeira (3/3, sem reparo)
                else:
                    resp_text = SPEC_COMPLIANT_PIDIGITS

                body = json.dumps({
                    "model": payload["model"],
                    "response": resp_text,
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 150,
                    "eval_count": 80,
                    "total_duration": 10000000,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(("127.0.0.1", 0), MockOllamaHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Monta mini-base isolada com 2 prompt models aprovados + 1 meta-prompt direto
                for pm in ("ministral-3.3b", "gemma3-4b"):
                    ap_dir = os.path.join(tmp, "prompts-aprovados", "pidigits")
                    os.makedirs(ap_dir, exist_ok=True)
                    with open(os.path.join(ap_dir, f"{pm}.txt"), "w", encoding="utf-8") as f:
                        f.write("cot/temp_0.7/python\n")
                    out_p = os.path.join(tmp, "outputs", "pidigits", pm, "cot", "temp_0.7")
                    os.makedirs(out_p, exist_ok=True)
                    with open(os.path.join(out_p, "python.txt"), "w", encoding="utf-8") as f:
                        f.write("### Prompt Structure\nImplement pidigits in Python.\n")

                meta_dir = os.path.join(tmp, "meta-prompts", "pidigits")
                os.makedirs(meta_dir, exist_ok=True)
                with open(os.path.join(meta_dir, "cot-python.txt"), "w", encoding="utf-8") as f:
                    f.write(
                        "You will generate a prompt for an LLM to implement pidigits in Python.\n"
                        "Output format: 10 digits per line.\n"
                        "IMPORTANT: Your output must be only the generated prompt text.\n"
                    )

                out_dir = os.path.join(tmp, "run_out")
                rc = ee.main([
                    "--mode", "all",
                    "--base-dir", tmp,
                    "--out-dir", out_dir,
                    "--ollama-host", f"http://127.0.0.1:{port}",
                    "--problems", "pidigits",
                    "--prompt-models", "ministral-3.3b,gemma3-4b",
                    "--code-models", "codegemma-7b,qwen2.5-coder-3b",
                    "--strategies", "cot",
                    "--temps", "0.7",
                    "--languages", "python",
                    "--samples-temp07", "3",
                    "--base-seed", "100",
                    "--max-repairs", "2",
                    "--suite", "all",
                ])
                self.assertEqual(rc, 0)

                # 2x2 crossed (4 tarefas) + 2 direct (2 tarefas) = 6 tarefas
                # Cada tarefa tem 3 amostras: sample0 (3 attempts), sample1 (2 attempts), sample2 (1 attempt) = 6 chamadas/tarefa
                self.assertEqual(len(received_requests), 6 * 6)

                with open(os.path.join(out_dir, "resumo_pass_at_k.csv"), encoding="utf-8") as f:
                    passk_rows = list(csv.DictReader(f))
                self.assertEqual(len(passk_rows), 6)
                for row in passk_rows:
                    self.assertEqual(row["n_samples"], "3")
                    self.assertEqual(row["c_initial"], "1")
                    self.assertEqual(row["c_final"], "3")
                    self.assertEqual(row["recovered_by_repair"], "2")
                    self.assertAlmostEqual(float(row["pass@1_initial"]), 1 / 3, places=3)
                    self.assertAlmostEqual(float(row["pass@1_final"]), 1.0, places=3)
                    self.assertAlmostEqual(float(row["pass@3_initial"]), 1.0, places=3)
                    self.assertAlmostEqual(float(row["pass@3_final"]), 1.0, places=3)

                with open(os.path.join(out_dir, "resumo_matriz_modelos.csv"), encoding="utf-8") as f:
                    mat_rows = list(csv.DictReader(f))
                pairs = {(r["mode"], r["prompt_source"], r["code_model"]) for r in mat_rows}
                self.assertEqual(
                    pairs,
                    {
                        ("crossed", "ministral-3.3b", "codegemma-7b"),
                        ("crossed", "ministral-3.3b", "qwen2.5-coder-3b"),
                        ("crossed", "gemma3-4b", "codegemma-7b"),
                        ("crossed", "gemma3-4b", "qwen2.5-coder-3b"),
                        ("direct", "direct-guide", "codegemma-7b"),
                        ("direct", "direct-guide", "qwen2.5-coder-3b"),
                    },
                )

                # Testa --resume no mesmo out_dir: todas as 18 amostras já concluídas -> 0 novas chamadas
                before_calls = len(received_requests)
                # Simula uma linha corrompida no final do checkpoint (queda abrupta)
                ckpt_path = os.path.join(out_dir, "checkpoint_rows.jsonl")
                with open(ckpt_path, "a", encoding="utf-8") as f:
                    f.write('{"truncated": true\n')
                rc_resume = ee.main([
                    "--mode", "all",
                    "--base-dir", tmp,
                    "--out-dir", out_dir,
                    "--resume",
                    "--ollama-host", f"http://127.0.0.1:{port}",
                    "--problems", "pidigits",
                    "--prompt-models", "ministral-3.3b,gemma3-4b",
                    "--code-models", "codegemma-7b,qwen2.5-coder-3b",
                    "--strategies", "cot",
                    "--temps", "0.7",
                    "--languages", "python",
                    "--samples-temp07", "3",
                    "--base-seed", "100",
                    "--max-repairs", "2",
                    "--suite", "all",
                ])
                self.assertEqual(rc_resume, 0)
                self.assertEqual(len(received_requests), before_calls)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
