# Análise Qualitativa e Figuras para o Artigo — Estudo CLBG com SLMs Locais

**Experimento:** `coleta_completa_20261223` (50h58m42s, 1.660 amostras / 4.940 inferências no Ollama, 17 candidatos únicos medidos em 9 grupos com 3×10 = 30 execuções intercaladas cada, 100% verificados por SHA-256 no $N$ de desempenho com CodeCarbon `3.3.3` via Windows 11 EMI + NVML).  
**Script gerador reproduzível:** `ollama/scripts/gerar_graficos_artigo.py`  
**Figuras geradas (PDF vetorial + PNG 300 DPI, largura calibrada para EISEJ 150 mm):** `ollama/experimentos/coleta_completa_20261223/figuras/`

---

## 1. Catálogo das Figuras Geradas

| Arquivo | Dimensão (EISEJ) | Pergunta de Pesquisa / Papel no Manuscrito |
| --- | --- | --- |
| `fig1_pipeline_funnel_modes.{pdf,png}` | `6.3 × 3.05 in` | **RQ1:** Funil de sobrevivência `direct` (22/864 = 2,55%) vs. `crossed` (0/796 = 0,00%) e taxonomia de falhas finais nos 6 problemas do CLBG. |
| `fig2_correctness_heatmap_models.{pdf,png}` | `6.3 × 3.15 in` | **RQ1:** Matriz Problema × Modelo (`direct`) e impacto do loop de reparo iterativo (+5 soluções recuperadas, ganho relativo de +29,4%). |
| `fig3_energy_time_forest.{pdf,png}` | `6.5 × 5.45 in` | **RQ2 & RQ3 (Figura central):** *Forest plot* com eixo dividido comparando os 17 candidatos únicos contra os baselines humanos (Δ% de energia e tempo, IC 95% bootstrap, $p$-valor Mann–Whitney, $|\delta|$ de Cliff e causa raiz algorítmica). |
| `fig4_stage2_distributions_energy_decomp.{pdf,png}` | `6.4 × 3.55 in` | **RQ2 & RQ3:** Distribuições normalizadas das 30 execuções (separação sem sobreposição, $|\delta|=1{,}00$) e decomposição de energia por componente (CPU Win11 EMI ~64–69%, RAM DDR5 ~18–22%, GPU idle NVML ~11–14%). |
| `fig5_inference_hardware_energy.{pdf,png}` | `6.35 × 3.15 in` | **Custo de Inferência & Hardware:** Energia por chamada decomposta em CPU/GPU/RAM e throughput (tok/s), evidenciando o gargalo MHA vs. GQA em GPU de 6 GB VRAM, além do custo amortizado por programa válido (39,4 Wh a 945,6 Wh). |
| `fig6_lifecycle_breakeven.{pdf,png}` | `6.1 × 3.25 in` | **Ciclo de Vida (Green SE):** Ponto de equilíbrio (*break-even*) entre energia de inferência (chamada única vs. custo amortizado) e economia de energia em execução para as 5 soluções em que SLMs venceram o baseline humano. |

Exemplo de inclusão no manuscrito EISEJ (`einformatica.cls`):
```latex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\textwidth]{figuras/fig3_energy_time_forest.pdf}
  \caption{Median execution time and energy consumption differences (\%) of all 17 unique validated SLM implementations against human CLBG baselines (30 interleaved runs, 95\% bootstrap CIs, 100\% SHA-256 verified at performance $N$).}
  \label{fig:energy-time-forest}
\end{figure}
```

---

## 2. Análise Qualitativa de Código: Por que os SLMs Venceram, Empataram ou Perderam?

A inspeção linha a linha das **17 implementações únicas medidas** contra os **9 baselines humanos oficiais do CLBG** revela que **nenhuma diferença significativa de energia decorreu de ruído ambiental** — todas têm uma causa raiz algorítmica, de estrutura de dados ou de interação com o compilador/JIT perfeitamente identificável no código-fonte.

### 2.1 Resumo Executivo dos 17 Candidatos Únicos

| Grupo ($N$) | Candidato SLM | Δ Tempo (%) | Δ Energia (%) | $p$ (Energia) | Cliff's $\delta$ | Causa Raiz Qualitativa |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `spectral-norm` / Python (1500) | `llama3.1-8b` FS T=0.7 [R] | **−44,23%** | **−44,77%** | `3.0e-11` | `−1.00` (large) | Pré-computa matriz $A[N][N]$ em RAM (**40× menos chamadas a `eval_A`**) |
| `spectral-norm` / Python (1500) | `qwen2.5-coder-3b` CoT T=0.7 | **−43,38%** | **−43,67%** | `3.0e-11` | `−1.00` (large) | Pré-computa matriz $A[N][N]$ em RAM (**40× menos chamadas a `eval_A`**) |
| `spectral-norm` / Python (1500) | `llama3.1-8b` CoT T=0.7 [R] | **−42,04%** | **−42,42%** | `3.0e-11` | `−1.00` (large) | Pré-computa matriz $A[N][N]$ em RAM (**40× menos chamadas a `eval_A`**) |
| `spectral-norm` / Java (5500) | `qwen2.5-coder-7b` CoT T=0 | **−11,51%** | **−10,80%** | `3.0e-11` | `−1.00` (large) | Acumulação direta `v[i] += ...` gera IR mais rápido no HotSpot C2 JIT |
| `spectral-norm` / Java (5500) | `qwen2.5-coder-7b` CoT T=0.7 | **−11,40%** | **−10,31%** | `3.0e-11` | `−1.00` (large) | Acumulação direta `v[i] += ...` gera IR mais rápido no HotSpot C2 JIT |
| `spectral-norm` / Python (1500) | `qwen2.5-coder-7b` CoT T=0.7 | +0,41% | −0,08% | `0.326` | `+0.15` (small) | Matriz implícita (equivalente ao baseline); calcula $AA^T$ (mesma norma) |
| `spectral-norm` / Python (1500) | `qwen2.5-coder-7b` FS T=0.7 | +0,95% | +0,15% | `0.077` | `+0.27` (small) | Matriz implícita (equivalente ao baseline) |
| `binary-trees` / C++ (21) | `qwen2.5-coder-7b` CoT T=0 | +0,05% | +0,61% | `0.145` | `+0.22` (small) | `struct TreeNode` com `new`/`delete` equivalente ao baseline |
| `binary-trees` / C++ (21) | `qwen2.5-coder-7b` FS T=0 | +0,15% | +0,67% | `0.038` | `+0.31` (small) | `struct TreeNode` com `new`/`delete` equivalente ao baseline |
| `fannkuch-redux` / Java (12) | `codegemma-7b` CoT T=0.7 [R] | **+7,78%** | **+8,98%** | `3.0e-11` | `+1.00` (large) | `Arrays.copyOf(perm1, N)` dentro do loop de $12!$ (mitigado por TLAB/JIT) |
| `pidigits` / Python (10000) | `qwen2.5-coder-7b` CoT T=0 | **+25,81%** | **+25,06%** | `3.0e-11` | `+1.00` (large) | Omite guarda `if q > r: continue` (divisões `BigInt` extras) + 3 wrappers |
| `spectral-norm` / C++ (5500) | `qwen2.5-coder-7b` CoT T=0.7 | **+26,64%** | **+26,35%** | `3.0e-11` | `+1.00` (large) | Mesmo idioma `v[i] += ...` sofre penalidade de *aliasing* de ponteiro no GCC |
| `fannkuch-redux` / Python (10) | `qwen2.5-coder-7b` FS T=0.7 | **+33,14%** | **+32,09%** | `3.0e-11` | `+1.00` (large) | `q[:k+1][::-1]` (cópia dupla) + concatenação `[perm1[0]]` + chama `flip` se `perm1[0]==0` |
| `fannkuch-redux` / C++ (12) | `qwen2.5-coder-7b` CoT T=0.7 | **+68,62%** | **+72,84%** | `3.0e-11` | `+1.00` (large) | `std::vector<int> perm(perm1)` aloca/libera *heap* ~439 milhões de vezes no loop |
| `binary-trees` / Python (18) | `qwen2.5-coder-7b` FS T=0.7 | **+443,26%** | **+425,30%** | `3.0e-11` | `+1.00` (large) | Classe `TreeNode` sem `__slots__` (dict + `__init__`) vs. tuplas `(l, r)` |
| `binary-trees` / Python (18) | `qwen2.5-coder-7b` CoT T=0.7 | **+486,66%** | **+455,72%** | `3.0e-11` | `+1.00` (large) | Classe `TreeNode` sem `__slots__` + atribuições/chamadas extras (`del tree`) |
| `binary-trees` / Python (18) | `qwen2.5-coder-7b` FS T=0 | **+614,78%** | **+576,66%** | `3.0e-11` | `+1.00` (large) | Classe `TreeNode` **+** `deallocate_tree()` recursiva *no-op* (percorre tudo 2×!) |

---

### 2.2 Estudo de Caso A — Como os SLMs Economizaram −42,4% a −44,8% de Energia em `spectral-norm` (Python): *Space–Time Trade-off* e Validade de Construto

O baseline humano do CLBG para `spectral-norm` em Python avalia a matriz $A$ **implicitamente** em cada multiplicação matriz-vetor:
```python
# Baseline humano (ollama/baselines-clbg/spectral-norm/spectral-norm.py)
def eval_a_times_u(u):
    n = len(u)
    return [sum(eval_a(i, j) * u[j] for j in range(n)) for i in range(n)]
```
Como o método das potências executa 10 iterações com duas aplicações de $A^T A$ por iteração ($10 \times 2 \times 2 = 40$ multiplicações), o baseline invoca `eval_a(i, j)` **$40 \times N^2 = 90.000.000$ vezes** para $N = 1500$, incorrendo no alto custo de criação de *frames* de função em CPython.

Em contraste, as três implementações vencedoras (`llama3.1-8b` CoT, `llama3.1-8b` Few-Shot e `qwen2.5-coder-3b` CoT) **materializam a matriz $A$ inteira em memória uma única vez**:
```python
# llama3.1-8b (fewshot, T=0.7, sample 1, attempt 2) — -44,77% energia
A = [[eval_A(i, j, N) for j in range(N)] for i in range(N)]
```
Isso reduz as invocações de `eval_A` de **90 milhões para 2,25 milhões (fator 40×)**, reduzindo o tempo mediano de `11,64 s` para `6,49 s` (`−44,23%`) e a energia mediana de `580,4 J` para `320,6 J` (`−44,77%`).

**Implicação metodológica crítica para a Discussão / *Threats to Validity*:**
1. **Troca tempo-memória oculta:** Embora a saída seja bit-a-bit idêntica (SHA-256 validado), a especificação clássica do CLBG trata $A$ como uma matriz infinita/implícita ($O(N)$ de memória). A materialização exige $O(N^2)$ de RAM (~72 MB em listas de `float` Python para $N=1500$, mas escalaria para >1 GB em $N=5500$ — o que se tornaria inviável ou paginaria em máquinas com pouca RAM).
2. **Aderência à especificação implícita:** O `qwen2.5-coder-7b` (CoT e Few-Shot) seguiu fielmente o modelo implícito $O(N)$ e empatou estatisticamente com o baseline humano (`−0,08%`, $p=0{,}326$; `+0,15%`, $p=0{,}077$). Curiosamente, a variante CoT do `qwen2.5-coder-7b` inverteu a ordem da composição (`eval_A_times_u(eval_At_times_u(u))`, computando $AA^T$ em vez de $A^TA$), o que é matematicamente invariante para a norma espectral pois $\lambda_{\max}(AA^T) = \lambda_{\max}(A^TA) = \|A\|_2^2$.

---

### 2.3 Estudo de Caso B — O Mesmo Idioma de Código, Efeitos Opostos por Compilador: `spectral-norm` em C++ (+26,4% Energia) vs. Java (−10,8% Energia)

Um dos achados mais surpreendentes do estudo ocorreu no `qwen2.5-coder-7b` resolvendo o **mesmo problema (`spectral-norm`, $N=5500$)** com o **mesmo padrão sintático** — acumular a soma interna diretamente no vetor de saída (`v[i] += ...`) em vez de usar um acumulador escalar local (`double sum = 0.0; ... v[i] = sum;`):

```cpp
// qwen2.5-coder-7b em C++ (+26,64% tempo, +26,35% energia)
for (int i = 0; i < N; ++i) {
    v[i] = 0.0;
    for (int j = 0; j < N; ++j) {
        v[i] += eval_A(i, j) * u[j];   // GCC assume possível aliasing entre u e v!
    }
}
```
```java
// qwen2.5-coder-7b em Java (-11,51% tempo, -10,80% energia)
for (int i = 0; i < N; i++) {
    v[i] = 0.0;
    for (int j = 0; j < N; j++) {
        v[i] += evalA(i, j) * u[j];    // HotSpot C2 JIT gera código ~11% mais rápido!
    }
}
```

**Verificação empírica controlada (ablação no OpenJDK 21 HotSpot, $N=3000$, 3 execuções cada):**
Para isolar se o ganho em Java provinha da passagem de `int N`, da variável `int k` ou da acumulação em `av[i]`, executamos quatro variantes controladas na mesma JVM:
- `A_baseline` (`double sum = 0.0; sum += ...; av[i] = sum;`): **1,032 s** (mediana)
- `C_pass_N_param` (mesmo acumulador escalar `sum`, passando `int n`): **1,029 s** (−0,3%, sem efeito)
- `B_accum_in_array` (**apenas** trocando `sum +=` por `av[i] +=`): **0,914 s** (**−11,4%**, reproduzindo integralmente o ganho experimental de −11,4%/−11,5%!)
- `D_both_N_and_array` (`int n` + `int k` + `av[i] +=`): **0,919 s** (**−11,0%**)

**Conclusão técnica:**
- Em **C++ (`g++ -O3`)**, referências `std::vector<double>&` não possuem garantia de não-*aliasing* (`__restrict__`). Ao acumular em `v[i]`, o compilador precisa recarregar e gravar `v[i]` em memória a cada iteração `j` (60,5 milhões de acessos redundantes por multiplicação), causando **+26,4% de consumo energético**.
- Em **Java (OpenJDK 21 HotSpot C2)**, o compilador JIT insere guarda de não-*aliasing* em tempo de execução e aplica um escalonamento de instruções / desenrolamento de loop distinto sobre a forma de IR `av[i] += ...`, reduzindo o tempo e a energia em **−10,3% a −10,8%**.
- **Lição para Engenharia de Software Verde com LLMs:** A eficiência energética de código gerado por SLMs **não é uma propriedade intrínseca do algoritmo isolado** — o mesmo idioma sintático pode atuar como *anti-pattern* em um compilador (GCC/C++) e como micro-otimização acidental em outro (HotSpot C2/Java).

---

### 2.4 Estudo de Caso C — O Custo Catastrófico de Abstrações Não-Idiomáticas e Transferência de Modelo Mental C→Python (`binary-trees` Python: +425% a +577% Energia)

Em `binary-trees` (Python, $N=18$), todas as três variantes aprovadas do `qwen2.5-coder-7b` foram **5,2× a 6,8× mais custosas em energia** que o baseline humano (`239,8 J` vs. `1.259,6 J` a `1.622,6 J`). Dois *anti-patterns* explicam 100% da discrepância:

1. **Abstração OOP pesada sem `__slots__` vs. tuplas nativas:**
   - O baseline humano representa cada nó como uma 2-tupla `(left, right)`, alocada diretamente da *freelist* em C do CPython (~56 bytes, sem tabela `__dict__`, sem chamada de método `__init__`).
   - Todas as soluções do `qwen2.5-coder-7b` criaram `class TreeNode:` **sem `__slots__`**, alocando um dicionário `__dict__` por nó (~152+ bytes, ~3× pressão no coletor de lixo) e disparando dezenas de milhões de chamadas Python a `__init__`. Isso sozinho explica os **+425,3% a +455,7%** de excesso energético.
2. **Transferência espúria de gerenciamento manual de memória (C/C++ → Python):**
   - Na pior variante (`fewshot`, $T=0$, **+576,7% de energia / +614,8% de tempo**), o SLM sintetizou uma função recursiva `deallocate_tree(tree)` completamente **no-op**:
     ```python
     def deallocate_tree(tree):
         if tree.left is not None:
             deallocate_tree(tree.left)
         if tree.right is not None:
             deallocate_tree(tree.right)
     ```
   - Como o prompt-guia do CLBG menciona "allocate and deallocate trees" (conceito relevante em C++), o modelo literalizou uma travessia recursiva inteira que **não libera memória alguma**, apenas dobrando o número de visitas a cada nó e adicionando ~130 pontos percentuais extras de desperdício energético sobre a classe `TreeNode`!

---

### 2.5 Estudo de Caso D — Alocações no *Hot Loop* e Omissão de Atalhos Algorítmicos (`fannkuch-redux` e `pidigits`)

- **`fannkuch-redux` em C++ (+72,8% energia) e Java (+9,0% energia):** Tanto `qwen2.5-coder-7b` (C++) quanto `codegemma-7b` (Java) **alocaram o vetor temporário `perm` dentro do laço principal de $12! = 479.001.600$ iterações** (`std::vector<int> perm(perm1);` em C++ e `int[] perm = Arrays.copyOf(perm1, N);` em Java — neste último, inclusive quando `perm1[0] == 0`), enquanto os baselines humanos pré-alocam o buffer **uma única vez** fora do laço. Em C++, ~439 milhões de chamadas `new`/`delete` no *heap* inflaram a energia em **+72,8%**; em Java, o alocador rápido TLAB e a análise de escape da JVM amorteceram o mesmo erro para **+9,0%**.
- **`fannkuch-redux` em Python (+32,1% energia):** O `qwen2.5-coder-7b` chamou `flip()` mesmo quando `perm1[0] == 0`, usou fatiamento duplo (`q[:k+1] = q[:k+1][::-1]` criando duas listas temporárias em vez de `perm[k::-1]`), e rotacionou por concatenação (`perm1[1:r+1] + [perm1[0]]`).
- **`pidigits` em Python (+25,1% energia):** O `qwen2.5-coder-7b` omitiu a guarda de poda rápida `if q > r: continue` do algoritmo *spigot* de Gibbons, executando duas divisões inteiras de precisão arbitrária (`BigInt` de milhares de dígitos) desnecessárias a cada passo sem emissão de dígito; além disso, encapsulou operações triviais em três funções auxiliares (`next_step`, `extract`, `produce`) e importou `decimal.Decimal`/`getcontext().prec = N + 10` como código morto nunca utilizado.

---

## 3. Eficácia das Melhorias Metodológicas (Estágio 1)

### 3.1 Eliminação da Cascata de Perdas (`direct` 2,55% vs. `crossed` 0,00%)
Apesar de ambos os modos apresentarem taxas de compilação (~71–79%) e execução (~47–53%) muito semelhantes (Fig. 1a), **todas as 22 implementações válidas vieram do modo `direct` (22/864 = 2,55%)**, enquanto o pipeline de dois estágios `crossed` produziu **0/796 (0,00%)**. A causa é a perda acumulativa de precisão semântica quando um primeiro SLM reescreve a especificação técnica (omissões de regras de arredondamento, *padding* ou constantes do LCG).

### 3.2 Prevenção de Falsos Positivos pela Suíte de Casos de Borda (`--suite all`)
A validação multi-caso (`3` entradas por problema) impediu **4 falsos positivos** que teriam passado pela validação legada de entrada única (`N` canônico), incluindo **2 casos emblemáticos no modo `crossed`**:
- `mandelbrot/java` (`mistral-7b` → `qwen2.5-coder-3b`): passou em $N=200$ e $N=64$ (múltiplos de 8), mas **falhou em $N=13$** (erro no *bit-packing* do último byte parcial).
- `pidigits/python` (`ministral-3.3b` → `qwen2.5-coder-3b`, CoT $T=0$): passou em $N=30$ e $N=100$ (múltiplos de 10), mas **falhou em $N=27$** (falta de preenchimento com espaços à direita na última linha).

### 3.3 Anatomia das 5 Recuperações pelo Loop de Reparo Iterativo (+29,4%)
O feedback diagnóstico de execução/diff recuperou **5 de 22 soluções (22,7% do total aprovado; ganho de +29,4% sobre os 17 acertos iniciais)**, sendo **100% responsável** pelos únicos acertos de `llama3.1-8b` (2/2) e `codegemma-7b` (1/1):
1. `fannkuch-redux/java` (`codegemma-7b`, att 0 → 1): corrigiu um erro *off-by-one* clássico na rotação (`i < r - 1` / `perm1[r - 1]` → `i < r` / `perm1[r]`).
2. `spectral-norm/python` (`llama3.1-8b` CoT, att 0 → 2): substituiu $A^T(A^T u)$ por $A^T(Au)$ após falhar em $N=10$ e $N=100$ (tinha passado trivialmente em $N=1$).
3. `spectral-norm/python` (`llama3.1-8b` FS, att 0 → 2): sintetizou a função ausente `matrix_multiply_transpose` (att 0 calculava apenas $Au$).
4. `binary-trees/python` (`qwen2.5-coder-7b` CoT s4, att 0 → 1): corrigiu `NameError: stretch_tree is not defined` (embora tenha introduzido dupla alocação redundante no reparo).
5. `binary-trees/python` (`qwen2.5-coder-7b` FS s4, att 0 → 2): corrigiu acumulação de `check_sum` que imprimia `check_tree(long_lived_tree)` em todas as profundidades.

### 3.4 Por que `fasta` (0/144) e `mandelbrot` (0/144) Zeraram Mesmo no Modo `direct`?
- **`mandelbrot` (99/144 = 69% *wrong output*):** Exige saída binária PBM (`P4`) com empacotamento *bit-a-bit* MSB-first, preenchimento de bits finais para $N \not\equiv 0 \pmod 8$ e precisão exata de ponto flutuante na fronteira $|z|^2 \le 4{,}0$. Quase todos os programas executaram sem erro, mas divergiram em poucos bits da referência binária (`cmp`).
- **`fasta` (36% *runtime*, 35% *wrong output*, 27% *compilation*):** Exige replicação exata do gerador congruencial linear (`IM=139968, IA=3877, IC=29573, seed=42`), distribuição cumulativa de probabilidades para duas tabelas (`IUB` e `Homo sapiens`), repetição circular da sequência `ALU` e quebra estrita a cada 60 caracteres — a alta densidade de detalhes acoplados excedeu a fidelidade de contexto dos SLMs de 3B–8B.
- **`pidigits` (78/144 = 54% *compilation*):** Concentrou erros de compilação em C++/Java por dependência de bibliotecas de precisão arbitrária (12 falhas em C++ por ausência de `libgmp` no MinGW Windows, além de erros com `BigInteger` em Java) e 22 *timeouts* (15 s) em laços *spigot* divergentes.

---

## 4. Gargalo Arquitetural de Inferência (MHA vs. GQA em 6 GB VRAM) e *Break-Even* de Ciclo de Vida

### 4.1 Perfil Energético e de Hardware da Inferência (4.940 chamadas = 4,941 kWh / 543,3 g CO₂)

| Modelo SLM | Arquitetura KV-Cache | Velocidade (tok/s) | Tempo médio/chamada | Energia/chamada (Wh) | Decomposição CPU / GPU / RAM | Amortizado no `direct` (Wh / correto) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `qwen2.5-coder:3b` | GQA 2 heads (100% GPU) | **60,45** | 10,62 s | **0,431 Wh** | 28,7% / **54,9%** / 16,3% | 142,9 Wh (15,7 g CO₂) |
| `qwen2.5-coder:7b` | GQA 4 heads (~parcial GPU) | 22,69 | 25,12 s | 0,995 Wh | 41,6% / 43,3% / 15,2% | **39,4 Wh (4,3 g CO₂)** |
| `llama3.1:8b` | GQA 8 heads (offload parcial) | 17,48 | 33,62 s | 1,191 Wh | 44,2% / 39,0% / 16,8% | 400,3 Wh (44,0 g CO₂) |
| `codegemma:7b` | **MHA 16 heads** (9B, spill CPU) | **10,19** | **46,17 s** | **1,383 Wh** | **65,4%** / 15,1% / 19,5% | **945,6 Wh (104,0 g CO₂)** |

Em uma GPU de consumidor com 6 GB de VRAM (RTX 3050 Laptop, ~4,9 GB livres), a arquitetura de atenção (`MHA` vs. `GQA`) determina diretamente o perfil energético: o `codegemma:7b` (na prática ~9B parâmetros com MHA de 16 cabeças KV, exigindo 9,7 GB com `ctx=8192`) despeja 58% das camadas na CPU, queimando **65,4% de sua energia na CPU** a apenas 10,2 tok/s e custando **24× mais energia amortizada por solução correta** que o `qwen2.5-coder:7b` (`945,6 Wh` vs. `39,4 Wh`).

### 4.2 Ponto de Equilíbrio (*Break-Even*) do Ciclo de Vida Energético (Fig. 6)

Mesmo nos **5 casos (de 17)** em que o código gerado por SLM consumiu menos energia por execução que o baseline humano, é necessário amortizar o custo energético da inferência local:

| Benchmark / Linguagem | Modelo SLM | Economia por execução (J) | *Break-even* (1 chamada) | *Break-even* (amortizado `direct`) |
| --- | --- | ---: | ---: | ---: |
| `spectral-norm` / Python | `qwen2.5-coder:3b` CoT | 253,4 J (−43,7%) | **6,3 execuções** | **2.030 execuções** |
| `spectral-norm` / Python | `llama3.1:8b` Few-Shot [R] | 259,8 J (−44,8%) | **17,1 execuções** | **5.547 execuções** |
| `spectral-norm` / Python | `llama3.1:8b` CoT [R] | 246,2 J (−42,4%) | **18,1 execuções** | **5.854 execuções** |
| `spectral-norm` / Java | `qwen2.5-coder:7b` CoT T=0 | 15,6 J (−10,8%) | **250,5 execuções** | **9.092 execuções** |
| `spectral-norm` / Java | `qwen2.5-coder:7b` CoT T=0.7 | 14,9 J (−10,3%) | **262,3 execuções** | **9.519 execuções** |
| Demais 12/17 implementações | (4 empates, 8 piores) | ≤ 0 J | **Nunca amortiza** | **Nunca amortiza** |

**Mensagem principal para o artigo:** Sob uma lente de ciclo de vida completo (*generation + execution*), gerar código com SLMs locais só produz saldo energético líquido positivo em cenários simultaneamente raros: (i) o código passa em validação rigorosa com baixo custo amortizado de tentativas, (ii) oferece ganho real de eficiência em execução (como os 5 casos acima), e (iii) o artefato é executado milhares de vezes em produção (`≥ 2.030–9.519` execuções). Para scripts pontuais ou quando o SLM introduz *anti-patterns* silenciosos (+9% a +577% de energia), o custo combinado de inferência e execução é estritamente pior que implementações humanas idiomáticas.
