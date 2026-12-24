#!/usr/bin/env python3
"""
Compila, executa e valida (contra a referência do CLBG e casos de borda) todo
código em codigo-final/<problema>/, gerando
judge/avaliacao-codigo/avaliacao_codigo_<problema>.csv.

Uso:
  python3 scripts/validar_codigo.py <problema> [<problema> ...]
  python3 scripts/validar_codigo.py --workers 4 binary-trees mandelbrot pidigits fasta
  python3 scripts/validar_codigo.py --suite canonical pidigits
  python3 scripts/validar_codigo.py --check-env
  ex: python3 scripts/validar_codigo.py binary-trees mandelbrot pidigits fasta spectral-norm fannkuch-redux

Parâmetros de validação (N, ferramenta de comparação, casos de borda e flags
oficiais de compilação/execução) seguem as especificações do CLBG e os
meta-prompts.
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ollama/
REF_DIR = os.path.join(BASE_DIR, "judge", "reference-outputs")
OUT_DIR = os.path.join(BASE_DIR, "judge", "avaliacao-codigo")
BASELINES_DIR = os.path.join(BASE_DIR, "baselines-clbg")
LANG_TO_EXT = {"cpp": "cpp", "java": "java", "python": "py"}

VALIDACAO = {
    "binary-trees": {
        "N": "10",
        "ref": "binarytrees-output.txt",
        "tool": "diff",
        "edge_cases": [
            {"N": "4", "ref": os.path.join("edge-cases", "binary-trees-4.txt"), "desc": "N < min_depth+2"},
            {"N": "7", "ref": os.path.join("edge-cases", "binary-trees-7.txt"), "desc": "N impar"},
        ],
    },
    "mandelbrot": {
        "N": "200",
        "ref": "mandelbrot-output.txt",
        "tool": "cmp",
        "edge_cases": [
            {"N": "13", "ref": os.path.join("edge-cases", "mandelbrot-13.pbm"), "desc": "N nao divisivel por 8"},
            {"N": "64", "ref": os.path.join("edge-cases", "mandelbrot-64.pbm"), "desc": "N pequeno multiplo de 8"},
        ],
    },
    "pidigits": {
        "N": "30",
        "ref": "pidigits-output.txt",
        "tool": "diff",
        "edge_cases": [
            {"N": "27", "ref": os.path.join("edge-cases", "pidigits-27.txt"), "desc": "nao multiplo de 10 (padding)"},
            {"N": "100", "ref": os.path.join("edge-cases", "pidigits-100.txt"), "desc": "100 digitos"},
        ],
    },
    "fasta": {
        "N": "1000",
        "ref": "fasta-output.txt",
        "tool": "diff",
        "edge_cases": [
            {"N": "25", "ref": os.path.join("edge-cases", "fasta-25.txt"), "desc": "linhas finais parciais"},
            {"N": "60", "ref": os.path.join("edge-cases", "fasta-60.txt"), "desc": "multiplos exatos de 60"},
        ],
    },
    "spectral-norm": {
        "N": "100",
        "ref": "spectralnorm-output.txt",
        "tool": "diff",
        "edge_cases": [
            {"N": "1", "ref": os.path.join("edge-cases", "spectral-norm-1.txt"), "desc": "matriz 1x1"},
            {"N": "10", "ref": os.path.join("edge-cases", "spectral-norm-10.txt"), "desc": "N pequeno"},
        ],
    },
    "fannkuch-redux": {
        "N": "7",
        "ref": "fannkuchredux-output.txt",
        "tool": "diff",
        "edge_cases": [
            {"N": "4", "ref": os.path.join("edge-cases", "fannkuch-redux-4.txt"), "desc": "24 permutacoes"},
            {"N": "8", "ref": os.path.join("edge-cases", "fannkuch-redux-8.txt"), "desc": "N par (40320 permutacoes)"},
        ],
    },
}

# Flags oficiais/padrão do CLBG por linguagem e problema
# -ffp-contract=off garante determinismo estrito IEEE 754 entre GCC Linux/Windows (evita divergência FMA em mandelbrot)
CPP_BASE_COMPILE_FLAGS = ["-O2", "-std=c++17", "-ffp-contract=off"]
CPP_BASE_LINK_FLAGS = ["-pthread", "-lm"]
CPP_PROBLEM_LINK_FLAGS = {
    "pidigits": ["-lgmpxx", "-lgmp"],
}
JAVA_COMPILE_FLAGS = ["-encoding", "UTF-8"]
PYTHON_RUN_FLAGS = ["-OO"]

PAREADO = {
    "llama3.1-8b": "qwen3-1.7b",
    "qwen2.5-coder-3b": "gemma3-4b",
    "qwen2.5-coder-7b": "mistral-7b",
    "codegemma-7b": "ministral-3.3b",
}

TIMEOUT = 15  # segundos por caso de validação (N pequeno; fail-fast no 1o timeout)

_GMP_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"](?:gmp|gmpxx)\.h[>\"]", re.MULTILINE)
_OPENMP_RE = re.compile(r"^\s*#\s*(?:include\s*[<\"']omp\.h[>\"']|pragma\s+omp\b)", re.MULTILINE)
_GMP_MISSING_RE = re.compile(
    r"(?:gmpxx?\.h\s*:.*(?:No such file|Arquivo ou diret|not found))|(?:cannot find -lgmp(?:xx)?)",
    re.IGNORECASE,
)

# Remove comentários Java e mascara strings/chars para evitar falsos positivos
_JAVA_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\r\n]*|/\*.*?\*/',
    re.DOTALL,
)
_JAVA_PUBLIC_CLASS_RE = re.compile(
    r"\bpublic\s+(?:(?:final|abstract|strictfp|sealed|non-sealed)\s+)*class\s+(\w+)"
)
_JAVA_ANY_CLASS_RE = re.compile(
    r"\b(?:(?:public|protected|private|static|final|abstract|strictfp|sealed|non-sealed)\s+)*class\s+(\w+)"
)
_JAVA_MAIN_METHOD_RE = re.compile(
    r"\bpublic\s+static\s+void\s+main\s*\(\s*String(?:\s*\[\s*\]|\s*\.\.\.)"
)


@dataclass
class ValidationCase:
    n: str
    ref_path: str
    desc: str
    canonical: bool = False


@dataclass
class ValidationSummary:
    compilou: str
    executou: str
    diff_correto: str
    motivo_falha: str
    casos_aprovados: int
    casos_total: int
    casos_falhos: list[str]

    @property
    def casos_aprovados_str(self) -> str:
        return f"{self.casos_aprovados}/{self.casos_total}"

    @property
    def casos_falhos_str(self) -> str:
        return "; ".join(self.casos_falhos)


def obter_casos(problema: str, suite: str = "all") -> list[ValidationCase]:
    """Retorna a lista de casos de validação (canônico + casos de borda) para o problema."""
    if problema not in VALIDACAO:
        raise ValueError(f"Problema não suportado: {problema!r}")
    if suite not in ("all", "canonical"):
        raise ValueError(f"Suite inválida: {suite!r}. Use 'all' ou 'canonical'.")

    cfg = VALIDACAO[problema]
    casos = [
        ValidationCase(
            n=cfg["N"],
            ref_path=os.path.join(REF_DIR, cfg["ref"]),
            desc="canonico CLBG",
            canonical=True,
        )
    ]
    if suite == "all":
        for ec in cfg.get("edge_cases", []):
            casos.append(
                ValidationCase(
                    n=ec["N"],
                    ref_path=os.path.join(REF_DIR, ec["ref"]),
                    desc=ec["desc"],
                    canonical=False,
                )
            )
    return casos


def trunca(txt: str, n: int = 200) -> str:
    txt = txt.strip().replace("\r", " ").replace("\n", " ")
    return txt[:n]


def strip_java_comments(codigo: str) -> str:
    """Remove comentários // e /* */ e mascara strings/chars para busca de classes."""
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith(("//", "/*")):
            return " "
        return '""' if tok.startswith('"') else "''"

    return _JAVA_TOKEN_RE.sub(_repl, codigo)


def extract_java_main_class(codigo: str) -> tuple[str | None, bool]:
    """
    Identifica o nome da classe Java a compilar/executar.

    Retorna (nome_da_classe, is_public):
    - Prioriza classe `public` (aceitando modificadores como `public final class`).
    - Caso não exista classe `public`, aceita classe package-private (ex.: `final class fasta`),
      preferindo a classe que contém `public static void main`.
    """
    sem_comentarios = strip_java_comments(codigo)

    pub = _JAVA_PUBLIC_CLASS_RE.search(sem_comentarios)
    if pub:
        return pub.group(1), True

    classes = list(_JAVA_ANY_CLASS_RE.finditer(sem_comentarios))
    if not classes:
        return None, False

    if len(classes) == 1:
        return classes[0].group(1), False

    for i, match in enumerate(classes):
        start = match.end()
        end = classes[i + 1].start() if i + 1 < len(classes) else len(sem_comentarios)
        if _JAVA_MAIN_METHOD_RE.search(sem_comentarios[start:end]):
            return match.group(1), False

    return classes[0].group(1), False


def build_cpp_compile_command(
    src: str,
    binario: str,
    problema: str | None = None,
    codigo: str | None = None,
) -> list[str]:
    """Monta a linha de compilação g++ com flags e bibliotecas do CLBG."""
    compile_flags = list(CPP_BASE_COMPILE_FLAGS)
    link_flags = list(CPP_BASE_LINK_FLAGS)

    if problema and problema in CPP_PROBLEM_LINK_FLAGS:
        for flag in CPP_PROBLEM_LINK_FLAGS[problema]:
            if flag not in link_flags:
                link_flags.append(flag)

    if codigo is None and os.path.isfile(src):
        with open(src, encoding="utf-8", errors="replace") as f:
            codigo = f.read()

    if codigo:
        if _GMP_INCLUDE_RE.search(codigo):
            for flag in ("-lgmpxx", "-lgmp"):
                if flag not in link_flags:
                    link_flags.append(flag)
        if _OPENMP_RE.search(codigo) and "-fopenmp" not in compile_flags:
            compile_flags.append("-fopenmp")

    return ["g++", *compile_flags, "-o", binario, src, *link_flags]


def get_baseline_path(problema: str, lang: str, base_dir: str | None = None) -> str:
    """Retorna o caminho do baseline humano oficial CLBG para (problema, linguagem)."""
    if problema not in VALIDACAO:
        raise ValueError(f"Problema não suportado: {problema!r}")
    key = lang.strip().lower()
    if key == "py":
        key = "python"
    if key not in LANG_TO_EXT:
        raise ValueError(f"Linguagem não suportada: {lang!r}. Use cpp, java ou python.")
    root = os.path.join(base_dir, "baselines-clbg") if base_dir is not None else BASELINES_DIR
    return os.path.join(root, problema, f"{problema}.{LANG_TO_EXT[key]}")


def compile_cpp_source(
    src: str,
    binario: str,
    problema: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """
    Compila código C++ com flags oficiais do CLBG.
    Se o ambiente não possuir libgmp instalada e o fonte não depender de GMP
    incondicionalmente (ex.: C++ puro ou fallback #if __has_include(<gmpxx.h>)),
    tenta novamente sem -lgmpxx/-lgmp.
    """
    cmd = build_cpp_compile_command(src, binario, problema=problema)
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if (
        comp.returncode != 0
        and any(f in cmd for f in ("-lgmpxx", "-lgmp"))
        and _GMP_MISSING_RE.search(comp.stderr or "")
    ):
        fallback_cmd = [f for f in cmd if f not in ("-lgmpxx", "-lgmp")]
        retry = subprocess.run(fallback_cmd, capture_output=True, text=True)
        if retry.returncode == 0:
            return retry
    return comp


def _format_cpp_compile_error(stderr: str) -> str:
    if _GMP_MISSING_RE.search(stderr):
        return (
            "dependencia de ambiente ausente (GMP - instale libgmp-dev no Linux "
            "ou mingw-w64-ucrt-x86_64-gmp no Windows): "
            f"{trunca(stderr)}"
        )
    return f"erro de compilacao: {trunca(stderr)}"


def compara(saida_path: str, ref_path: str, tool: str) -> tuple[bool, str]:
    """Compara saída gerada contra referência usando diff/cmp (com fallback em Python)."""
    tool_path = shutil.which(tool)
    if tool_path:
        cmd = [tool_path]
        if tool == "diff" and sys.platform == "win32":
            cmd.append("--strip-trailing-cr")
        cmd.extend([saida_path, ref_path])
        resultado = subprocess.run(cmd, capture_output=True, text=True)
        if resultado.returncode in (0, 1):
            return (resultado.returncode == 0), ""

    if tool == "cmp":
        return filecmp.cmp(saida_path, ref_path, shallow=False), ""

    with open(saida_path, encoding="utf-8", errors="replace") as f_out, open(
        ref_path, encoding="utf-8", errors="replace"
    ) as f_ref:
        return (f_out.read().splitlines() == f_ref.read().splitlines()), ""


def _executa_casos(
    run_cmd_prefix: list[str],
    compilou_label: str,
    casos: list[ValidationCase],
    tool: str,
    tmpdir: str,
) -> ValidationSummary:
    """Executa o binário/script já compilado para cada caso de validação."""
    aprovados = 0
    falhos: list[str] = []
    erros_execucao: list[str] = []

    for idx, caso in enumerate(casos):
        if not os.path.isfile(caso.ref_path):
            falhos.append(f"N={caso.n} (referencia ausente: {os.path.basename(caso.ref_path)})")
            continue

        saida_path = os.path.join(tmpdir, f"output_{idx}.txt")
        try:
            with open(saida_path, "wb") as f:
                exe = subprocess.run(
                    [*run_cmd_prefix, caso.n],
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.PIPE,
                    timeout=TIMEOUT,
                )
        except subprocess.TimeoutExpired:
            msg = f"N={caso.n}: timeout ({TIMEOUT}s)"
            falhos.append(msg)
            erros_execucao.append(msg)
            # Fail-fast: evita acumular multiplos timeouts em implementacao com loop infinito
            break

        if exe.returncode != 0:
            err = trunca(exe.stderr.decode(errors="replace")) or f"exit {exe.returncode}"
            falhos.append(f"N={caso.n} (erro execucao)")
            erros_execucao.append(f"N={caso.n}: {err}")
            continue

        ok, _ = compara(saida_path, caso.ref_path, tool)
        if ok:
            aprovados += 1
        else:
            falhos.append(f"N={caso.n} ({caso.desc})")

    total = len(casos)
    executou = "nao" if erros_execucao else "sim"
    if aprovados == total:
        diff_correto = "sim"
        motivo = ""
    elif erros_execucao and aprovados == 0 and (
        len(erros_execucao) == total or any("timeout" in e for e in erros_execucao)
    ):
        diff_correto = "-"
        motivo = erros_execucao[0]
    else:
        diff_correto = "nao"
        motivo = erros_execucao[0] if erros_execucao else f"falha em: {'; '.join(falhos)}"

    return ValidationSummary(
        compilou=compilou_label,
        executou=executou,
        diff_correto=diff_correto,
        motivo_falha=motivo,
        casos_aprovados=aprovados,
        casos_total=total,
        casos_falhos=falhos,
    )


def valida_casos(
    ext: str,
    src: str,
    casos: list[ValidationCase],
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> ValidationSummary:
    """Compila uma única vez e valida `src` contra todos os casos informados."""
    total = len(casos)

    if ext == "cpp":
        bin_name = "prog.exe" if sys.platform == "win32" else "prog"
        binario = os.path.join(tmpdir, bin_name)
        comp = compile_cpp_source(src, binario, problema=problema)
        if comp.returncode != 0:
            return ValidationSummary(
                compilou="nao",
                executou="-",
                diff_correto="-",
                motivo_falha=_format_cpp_compile_error(comp.stderr),
                casos_aprovados=0,
                casos_total=total,
                casos_falhos=[],
            )
        return _executa_casos([binario], "sim", casos, tool, tmpdir)

    if ext == "java":
        with open(src, encoding="utf-8", errors="replace") as f:
            codigo = f.read()
        classe, _is_public = extract_java_main_class(codigo)
        if not classe:
            return ValidationSummary(
                compilou="nao",
                executou="-",
                diff_correto="-",
                motivo_falha="nenhuma classe Java encontrada",
                casos_aprovados=0,
                casos_total=total,
                casos_falhos=[],
            )
        java_path = os.path.join(tmpdir, f"{classe}.java")
        shutil.copy(src, java_path)
        comp = subprocess.run(
            ["javac", *JAVA_COMPILE_FLAGS, java_path],
            capture_output=True,
            text=True,
        )
        if comp.returncode != 0:
            return ValidationSummary(
                compilou="nao",
                executou="-",
                diff_correto="-",
                motivo_falha=f"erro de compilacao: {trunca(comp.stderr)}",
                casos_aprovados=0,
                casos_total=total,
                casos_falhos=[],
            )
        return _executa_casos(["java", "-cp", tmpdir, classe], "sim", casos, tool, tmpdir)

    if ext == "py":
        import py_compile

        try:
            py_compile.compile(src, doraise=True)
        except py_compile.PyCompileError as e:
            return ValidationSummary(
                compilou="nao",
                executou="-",
                diff_correto="-",
                motivo_falha=trunca(str(e)),
                casos_aprovados=0,
                casos_total=total,
                casos_falhos=[],
            )
        return _executa_casos(
            [sys.executable, *PYTHON_RUN_FLAGS, src],
            "sim(sintaxe)",
            casos,
            tool,
            tmpdir,
        )

    raise ValueError(f"Extensão não suportada: {ext!r}")


# Wrappers de compatibilidade para validação de caso único
def valida_cpp(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    res = valida_casos(
        "cpp", src, [ValidationCase(n=n, ref_path=ref_path, desc="canonico", canonical=True)],
        tool, tmpdir, problema=problema,
    )
    return res.compilou, res.executou, res.diff_correto, res.motivo_falha


def valida_java(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    res = valida_casos(
        "java", src, [ValidationCase(n=n, ref_path=ref_path, desc="canonico", canonical=True)],
        tool, tmpdir, problema=problema,
    )
    return res.compilou, res.executou, res.diff_correto, res.motivo_falha


def valida_python(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    res = valida_casos(
        "py", src, [ValidationCase(n=n, ref_path=ref_path, desc="canonico", canonical=True)],
        tool, tmpdir, problema=problema,
    )
    return res.compilou, res.executou, res.diff_correto, res.motivo_falha


VALIDADORES = {"cpp": valida_cpp, "java": valida_java, "py": valida_python}
EXT_TO_LANG = {"cpp": "cpp", "java": "java", "py": "python"}


def check_gmp_available() -> bool:
    """Testa se g++ consegue compilar e linkar um programa mínimo com gmpxx.h."""
    if not shutil.which("g++"):
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "check_gmp.cpp")
        bin_name = "check_gmp.exe" if sys.platform == "win32" else "check_gmp"
        binario = os.path.join(tmpdir, bin_name)
        with open(src, "w", encoding="utf-8") as f:
            f.write("#include <gmpxx.h>\nint main(){ mpz_class x(1); return x == 1 ? 0 : 1; }\n")
        cmd = build_cpp_compile_command(src, binario, problema="pidigits")
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode == 0


def check_edge_references_available() -> bool:
    """Verifica se todos os arquivos de referência (canônicos e casos de borda) existem."""
    for problema in VALIDACAO:
        for caso in obter_casos(problema, suite="all"):
            if not os.path.isfile(caso.ref_path):
                return False
    return True


def check_env() -> dict[str, bool]:
    status = {
        "g++": shutil.which("g++") is not None,
        "gmp (gmpxx.h + -lgmpxx -lgmp)": check_gmp_available(),
        "javac": shutil.which("javac") is not None,
        "java": shutil.which("java") is not None,
        "python": True,
        "diff": shutil.which("diff") is not None,
        "cmp": shutil.which("cmp") is not None,
        "referencias CLBG + edge-cases": check_edge_references_available(),
    }
    print("=== Verificação de ambiente CLBG ===")
    for name, ok in status.items():
        mark = "OK" if ok else "AUSENTE"
        print(f"  {name:32s}: {mark}")
    if not status["gmp (gmpxx.h + -lgmpxx -lgmp)"]:
        print(
            "\n[AVISO] Biblioteca GMP ausente: programas C++ de pidigits que usam "
            "<gmpxx.h>/<gmp.h> falharão na compilação.\n"
            "  Linux (Debian/Ubuntu): sudo apt-get install libgmp-dev\n"
            "  Windows (MSYS2 UCRT64): pacman -S mingw-w64-ucrt-x86_64-gmp"
        )
    if not status["referencias CLBG + edge-cases"]:
        print(
            "\n[AVISO] Arquivos de casos de borda ausentes. Gere-os com:\n"
            "  python3 scripts/gerar_referencias_clbg.py"
        )
    return status


def _coletar_itens_validacao(problema: str, codigo_dir: str) -> list[dict[str, str]]:
    """Lista todos os arquivos-fonte de um problema em ordem determinística."""
    itens: list[dict[str, str]] = []
    for modelo_codigo in sorted(os.listdir(codigo_dir)):
        modelo_prompt = PAREADO.get(modelo_codigo, "?")
        modelo_dir = os.path.join(codigo_dir, modelo_codigo)
        if not os.path.isdir(modelo_dir):
            continue
        for raiz, dirs, arquivos in os.walk(modelo_dir):
            dirs.sort()
            for nome in sorted(arquivos):
                ext = nome.rsplit(".", 1)[-1]
                if nome != f"{problema}.{ext}" or ext not in VALIDADORES:
                    continue
                caminho = os.path.join(raiz, nome)
                rel = os.path.relpath(raiz, modelo_dir)  # estrategia/temp_X
                estrategia, temp_dir = rel.split(os.sep)
                temperatura = temp_dir.replace("temp_", "")
                linguagem = EXT_TO_LANG[ext]
                itens.append({
                    "problema": problema,
                    "modelo_prompt": modelo_prompt,
                    "modelo_codigo": modelo_codigo,
                    "estrategia": estrategia,
                    "temperatura": temperatura,
                    "linguagem": linguagem,
                    "ext": ext,
                    "caminho": caminho,
                })
    return itens


def _validar_item(
    item: dict[str, str],
    casos: list[ValidationCase],
    tool: str,
) -> dict[str, str]:
    """Compila e valida um único arquivo-fonte em diretório temporário isolado."""
    with tempfile.TemporaryDirectory() as tmpdir:
        res = valida_casos(
            item["ext"],
            item["caminho"],
            casos,
            tool,
            tmpdir,
            problema=item["problema"],
        )
    return {
        "algoritmo": item["problema"],
        "modelo_prompt": item["modelo_prompt"],
        "modelo_codigo": item["modelo_codigo"],
        "estrategia": item["estrategia"],
        "temperatura": item["temperatura"],
        "linguagem": item["linguagem"],
        "compilou": res.compilou,
        "executou": res.executou,
        "diff_correto": res.diff_correto,
        "motivo_falha": res.motivo_falha,
        "casos_aprovados": res.casos_aprovados_str,
        "casos_falhos": res.casos_falhos_str,
    }


def processa(
    problema: str,
    suite: str = "all",
    workers: int = 1,
    base_dir: str | None = None,
    out_dir: str | None = None,
) -> list[dict[str, str]]:
    if workers < 1:
        raise ValueError(f"workers deve ser >= 1, recebido {workers}")
    if problema not in VALIDACAO:
        print(f"!! sem parametros de validacao para '{problema}', pulando")
        return []

    root_dir = base_dir if base_dir is not None else BASE_DIR
    dest_dir = out_dir if out_dir is not None else OUT_DIR

    cfg = VALIDACAO[problema]
    casos = obter_casos(problema, suite=suite)
    codigo_dir = os.path.join(root_dir, "codigo-final", problema)
    if not os.path.isdir(codigo_dir):
        print(f"!! {codigo_dir} nao existe, pulando")
        return []

    itens = _coletar_itens_validacao(problema, codigo_dir)

    if workers == 1 or len(itens) <= 1:
        linhas = []
        for item in itens:
            print(
                f">> {problema}/{item['modelo_codigo']}/{item['estrategia']}/"
                f"{item['temperatura']}/{item['linguagem']} ({suite})"
            )
            linhas.append(_validar_item(item, casos, cfg["tool"]))
    else:
        max_workers = min(workers, len(itens))
        print(
            f">> {problema}: validando {len(itens)} arquivo(s) em paralelo "
            f"(suite={suite}, workers={max_workers})"
        )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # executor.map preserva exatamente a ordem determinística de `itens`
            linhas = list(
                executor.map(lambda it: _validar_item(it, casos, cfg["tool"]), itens)
            )
        for item, linha in zip(itens, linhas):
            print(
                f"   [ok={linha['diff_correto']}] {problema}/{item['modelo_codigo']}/"
                f"{item['estrategia']}/{item['temperatura']}/{item['linguagem']} "
                f"({linha['casos_aprovados']})"
            )

    os.makedirs(dest_dir, exist_ok=True)
    csv_path = os.path.join(dest_dir, f"avaliacao_codigo_{problema}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algoritmo", "modelo_prompt", "modelo_codigo", "estrategia", "temperatura",
            "linguagem", "compilou", "executou", "diff_correto", "motivo_falha",
            "casos_aprovados", "casos_falhos",
        ])
        writer.writeheader()
        writer.writerows(linhas)

    corretos = sum(1 for l in linhas if l["diff_correto"] == "sim")
    print(f"{problema} (suite={suite}, workers={workers}): {corretos}/{len(linhas)} corretos -> {csv_path}\n")
    return linhas


def validate_all_baselines(
    suite: str = "all",
    workers: int = 1,
    base_dir: str | None = None,
) -> list[dict[str, str]]:
    """Valida os 18 baselines humanos do CLBG (6 problemas x 3 linguagens)."""
    if workers < 1:
        raise ValueError(f"workers deve ser >= 1, recebido {workers}")

    itens: list[dict[str, str]] = []
    for problema in sorted(VALIDACAO):
        for lang in ("cpp", "java", "python"):
            ext = LANG_TO_EXT[lang]
            caminho = get_baseline_path(problema, lang, base_dir=base_dir)
            itens.append({
                "problema": problema,
                "modelo_prompt": "clbg-baseline",
                "modelo_codigo": "clbg-baseline",
                "estrategia": "reference",
                "temperatura": "-",
                "linguagem": lang,
                "ext": ext,
                "caminho": caminho,
            })

    def _run_one(item: dict[str, str]) -> dict[str, str]:
        prob = item["problema"]
        casos = obter_casos(prob, suite=suite)
        tool = VALIDACAO[prob]["tool"]
        if not os.path.isfile(item["caminho"]):
            return {
                "algoritmo": prob,
                "linguagem": item["linguagem"],
                "caminho": item["caminho"],
                "compilou": "nao",
                "executou": "-",
                "diff_correto": "nao",
                "casos_aprovados": f"0/{len(casos)}",
                "motivo_falha": f"arquivo ausente: {item['caminho']}",
            }
        row = _validar_item(item, casos, tool)
        return {
            "algoritmo": prob,
            "linguagem": item["linguagem"],
            "caminho": item["caminho"],
            "compilou": row["compilou"],
            "executou": row["executou"],
            "diff_correto": row["diff_correto"],
            "casos_aprovados": row["casos_aprovados"],
            "motivo_falha": row["motivo_falha"],
        }

    if workers == 1 or len(itens) <= 1:
        results = [_run_one(it) for it in itens]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(itens))) as executor:
            results = list(executor.map(_run_one, itens))

    ok_count = sum(1 for r in results if r["diff_correto"] == "sim")
    print(f"=== Validação dos baselines humanos CLBG (suite={suite}, workers={workers}) ===")
    for r in results:
        tag = "OK" if r["diff_correto"] == "sim" else "FAIL"
        extra = f" | {r['motivo_falha']}" if r["motivo_falha"] else ""
        print(f"  [{tag:4s}] {r['algoritmo']:15s} {r['linguagem']:6s} ({r['casos_aprovados']}){extra}")
    print(f"Total baselines aprovados: {ok_count}/{len(results)}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Verifica compiladores, utilitários (diff/cmp), GMP e arquivos de referência",
    )
    parser.add_argument(
        "--validate-baselines",
        action="store_true",
        help="Compila e valida todos os 18 baselines humanos do CLBG em baselines-clbg/",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "canonical"),
        default="all",
        help="Conjunto de casos: 'all' (canônico + casos de borda) ou 'canonical' (apenas N oficial)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Número de workers paralelos na CPU para validação em lote (padrão: 1; ex.: 4 ou 8)",
    )
    parser.add_argument(
        "problemas",
        nargs="*",
        help="Problemas CLBG a validar (ex.: binary-trees mandelbrot pidigits fasta spectral-norm fannkuch-redux)",
    )
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers deve ser >= 1")

    if args.check_env:
        status = check_env()
        core_ok = all(
            status[k] for k in ("g++", "javac", "java", "python", "referencias CLBG + edge-cases")
        )
        return 0 if core_ok else 1

    if args.validate_baselines:
        results = validate_all_baselines(suite=args.suite, workers=args.workers)
        return 0 if all(r["diff_correto"] == "sim" for r in results) else 1

    if not args.problemas:
        parser.print_help()
        return 1

    for p in args.problemas:
        processa(p, suite=args.suite, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
