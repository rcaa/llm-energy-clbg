# Replication Package — Local Small Language Models on CLBG (Correctness & Energy Efficiency)

[![CI - Code Extraction & Pipeline Tests](https://github.com/rcaa/llm-energy-clbg/actions/workflows/ci.yml/badge.svg)](https://github.com/rcaa/llm-energy-clbg/actions/workflows/ci.yml)

Replication package, source code, human baselines, raw telemetry, statistical outputs, qualitative code inspection, and publication figures for:

> **Assessing the Functional Correctness and Energy Efficiency of Code Generation Using Local Small Language Models**  
> Iasmin Raquel de Souza Barros and Rodrigo Cardoso Amaral de Andrade — Federal University of the Agreste of Pernambuco (UFAPE), Brazil.

---

## 1. Repository Map

All artifacts for the **EISEJ CLBG study** live inside [`ollama/`](ollama/):

| Path | Description |
| --- | --- |
| `ollama/experimentos/coleta_completa_20261223/` | **Primary experimental dataset (51h run):** consolidated Stage 1 CSVs (`resultados_detalhados.csv`, `resumo_pass_at_k.csv`, `resumo_matriz_modelos.csv`, `codecarbon_inferencia.csv`), all 22 validated solutions (`aprovados/`), all 21,507 raw attempt files archived in `artifacts_all_attempts.tar.gz`, all Stage 2 interleaved energy measurements & statistical outputs (`medicoes_energia/`), qualitative code report (`analise_qualitativa.md`), and all 6 publication figures (`figuras/`). |
| `ollama/baselines-clbg/` | **18 official single-threaded human CLBG baselines** (`6 problems × 3 languages`: C++, Java, Python) + `MANIFEST.json`, all validated 3/3 in CI on Linux and Windows. |
| `ollama/meta-prompts/` | Structured Chain-of-Thought and Few-Shot guide prompts for all 6 CLBG problems × 3 languages (`binary-trees`, `fannkuch-redux`, `fasta`, `mandelbrot`, `pidigits`, `spectral-norm`). |
| `ollama/modelfiles/` | Exact Ollama Modelfiles (`num_ctx=8192`, `num_predict=4096`, temperatures `0` and `0.7`) and [`MODEL_DIGESTS.json`](ollama/modelfiles/MODEL_DIGESTS.json) recording the exact SHA-256 weight digests and GGUF quantizations (`Q4_K_M` / `Q4_0`) of all 8 SLMs. |
| `ollama/judge/` | Six-criterion prompt evaluation rubric (`metodologia_rubric_judge.pdf`), judge CSVs (`avaliacao_judge_*.csv`), and canonical + edge-case reference outputs (`reference-outputs/`). |
| `ollama/scripts/` | Experimental orchestrator (`executar_experimento.py`), robust code extractor (`extrair_codigo.py`), 3-case multi-language validator (`validar_codigo.py`), interleaved energy benchmarker (`medir_energia_intercalado.py`, `medir_aprovados_experimento.py`), non-parametric statistics (`analise_estatistica.py`), figure generator (`gerar_graficos_artigo.py`), and unit/E2E test suite (`test_*.py`). |
| `requirements.txt` | Pinned Python dependencies (`codecarbon==3.3.3`, `psutil==7.2.2`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`). |

> **Note on legacy directories:** Top-level folders outside `ollama/` (`algoritmos_benchmark/`, `algoritmos_gerados/`, `resultados/`, `saida/`, `scripts/`) belong to an earlier sorting-algorithm pilot using cloud APIs (Groq) and are preserved only for historical provenance; they are not part of the EISEJ local-SLM study.

---

## 2. Headline Results Summary (`coleta_completa_20261223`)

- **Stage 1 (Correctness & Local Inference — 1,660 samples / 4,940 Ollama calls):**
  - **Direct guide prompts:** `22 / 864` (**2.55%**) passed 3/3 edge-case validation (`17` initial + `5` recovered via 2-round execution-driven repair, **+29.4%** relative gain).
  - **Crossed two-stage pipeline:** `0 / 796` (**0.00%**) passed 3/3 validation despite 78.6% compilation and 52.8% execution rates.
  - **Edge-case filtering:** 3-case validation (`--suite all`) prevented **4 false positives** that passed the canonical CLBG input alone.
  - **Code models (`direct`):** `qwen2.5-coder:7b` (`17/216`, 39.4 Wh/valid), `llama3.1:8b` (`2/216`, both via repair, 400.3 Wh/valid), `qwen2.5-coder:3b` (`2/216`, 142.9 Wh/valid), `codegemma:7b` (`1/216`, via repair, 945.6 Wh/valid due to MHA 16-head VRAM spill onto CPU).
  - **Total local inference energy:** `4.941 kWh` / `543.3 g CO2eq` (Brazil grid, CodeCarbon `3.3.3`).
- **Stage 2 (Interleaved Execution Energy — 9 groups, 17 unique implementations, 3×10 = 30 runs each, 100% SHA-256 verified):**
  - **SLM better than human baseline (`5/17`, $p < 10^{-10}$, $\delta = -1.00$):** `spectral-norm/python` (`-42.4%` to `-44.8%` energy via $O(N^2)$ matrix precomputation) and `spectral-norm/java` (`-10.3%` to `-10.8%` via HotSpot C2 JIT optimization on `v[i] +=`).
  - **Statistical tie (`4/17`, $|\Delta E| \le 0.7\%$):** `binary-trees/cpp` and `qwen2.5-coder:7b` `spectral-norm/python`.
  - **SLM worse (`8/17`, $p < 10^{-10}$, $\delta = +1.00$):** `+9.0%` (`fannkuch-redux/java`) to `+576.7%` (`binary-trees/python`, `TreeNode` without `__slots__` + spurious no-op `deallocate_tree()`).
  - **Lifecycle break-even:** Even in the 5 winning cases, amortizing local inference energy requires **2,030–9,519 production executions** (or 6.3–262 runs under single-call generation).

---

## 3. Environment Setup

### Prerequisites
- **Python 3.12+**
- **C++ compiler:** `g++` (GCC/MinGW-w64; optionally `libgmp-dev` on Linux for GMP-based `pidigits`)
- **Java JDK:** OpenJDK 21 LTS (`javac` and `java`)
- **Ollama** (tested on `0.40.25` with `OLLAMA_FLASH_ATTENTION=1`) — required only if re-running Stage 1 inference from scratch

### Install Pinned Python Dependencies
```bash
pip install -r requirements.txt
```

---

## 4. Reproducing Artifacts Step-by-Step

### A. Verify All Unit Tests, Reference Oracles, and 18 Human Baselines (~30 s, no GPU/Ollama needed)
```bash
python ollama/scripts/gerar_referencias_clbg.py --verify
python ollama/scripts/validar_codigo.py --check-env
python ollama/scripts/validar_codigo.py --validate-baselines --suite all --workers 4
python -m unittest discover -s ollama/scripts -p "test_*.py" -v
```

### B. Regenerate All 6 Publication Figures (PDF + 300 DPI PNG) from Committed Data (~10 s)
```bash
python ollama/scripts/gerar_graficos_artigo.py \
  --exp-dir ollama/experimentos/coleta_completa_20261223
```
Outputs are written to `ollama/experimentos/coleta_completa_20261223/figuras/`.

### C. Re-run Non-Parametric Statistical Analysis on Any Stage 2 Group (~2 s)
```bash
python ollama/scripts/analise_estatistica.py \
  --interleaved-csv ollama/experimentos/coleta_completa_20261223/medicoes_energia/spectral-norm_java/medicoes_intercaladas_spectral-norm.csv \
  --candidate direct__direct-guide__qwen2.5-coder-7b__cot__t0__s0_a0 \
  --n-boot 10000
```

### D. Full End-to-End Replication (Stage 1 + Stage 2, Requires Local Ollama)
1. Pull the 8 base models (verify digests against [`ollama/modelfiles/MODEL_DIGESTS.json`](ollama/modelfiles/MODEL_DIGESTS.json)) and register the temperature-pinned Modelfiles:
   ```bash
   ollama create qwen2.5-coder-7b-temp0  -f ollama/modelfiles/gera-codigo-final/qwen2.5-coder-7b/Modelfile-temp0
   ollama create qwen2.5-coder-7b-temp07 -f ollama/modelfiles/gera-codigo-final/qwen2.5-coder-7b/Modelfile-temp07
   # Repeat for qwen2.5-coder-3b, llama3.1-8b, and codegemma-7b
   ```
2. Run Stage 1 (`direct` + `crossed`, deterministic seeding, 2-round repair, model-grouped scheduling, incremental checkpointing):
   ```bash
   python ollama/scripts/executar_experimento.py \
     --mode all --max-repairs 2 --suite all --group-by-model --resume \
     --out-dir ollama/experimentos/nova_coleta
   ```
3. Run Stage 2 (VRAM eviction, SHA-256 verification at performance $N$, 3×10 interleaved runs with CodeCarbon 3.3.3, and statistical analysis):
   ```bash
   python ollama/scripts/medir_aprovados_experimento.py \
     --exp-dir ollama/experimentos/nova_coleta
   ```

---

## 5. Hardware & Telemetry Reference (Original Study Host)

- **CPU:** 13th Gen Intel Core i7-13650HX (14 physical / 20 logical cores) — measured via Windows 11 EMI
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM) — measured via NVML
- **RAM:** 31.7 GB usable (32 GB DDR5)
- **OS & Runtime:** Windows 11 (10.0.26300, x86_64), Python 3.12.10, OpenJDK 21.0.13.1 LTS, Ollama 0.40.25, CodeCarbon 3.3.3 (`country_iso_code="BRA"`)

---

## 6. License & Citation

Code and scripts are released under the **MIT License** (see [`LICENSE`](LICENSE)); datasets, logs, and figures are released under **CC BY 4.0**. Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
