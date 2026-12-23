#!/usr/bin/env python3
"""
Compila, executa e valida (contra a referência do CLBG) todo código em
codigo-final/<problema>/, gerando judge/avaliacao-codigo/avaliacao_codigo_<problema>.csv
no mesmo formato usado antes da reavaliação do judge.

Uso:
  python3 scripts/validar_codigo.py <problema> [<problema> ...]
  python3 scripts/validar_codigo.py --check-env
  ex: python3 scripts/validar_codigo.py binary-trees mandelbrot pidigits fasta

Parâmetros de validação (N, ferramenta de comparação e flags oficiais de
compilação/execução) seguem as especificações do CLBG e os meta-prompts.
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ollama/
REF_DIR = os.path.join(BASE_DIR, "judge", "reference-outputs")
OUT_DIR = os.path.join(BASE_DIR, "judge", "avaliacao-codigo")

VALIDACAO = {
    "binary-trees": {"N": "10", "ref": "binarytrees-output.txt", "tool": "diff"},
    "mandelbrot":   {"N": "200", "ref": "mandelbrot-output.txt", "tool": "cmp"},
    "pidigits":     {"N": "30", "ref": "pidigits-output.txt", "tool": "diff"},
    "fasta":        {"N": "1000", "ref": "fasta-output.txt", "tool": "diff"},
}

# Flags oficiais/padrão do CLBG por linguagem e problema
CPP_BASE_COMPILE_FLAGS = ["-O2", "-std=c++17"]
CPP_BASE_LINK_FLAGS = ["-pthread", "-lm"]
CPP_PROBLEM_LINK_FLAGS = {
    "pidigits": ["-lgmpxx", "-lgmp"],
}
JAVA_COMPILE_FLAGS = ["-encoding", "UTF-8"]
PYTHON_RUN_FLAGS = ["-OO"]

PAREADO = {
    "llama3.1-8b": "qwen3-1.7b",
    "stable-code-3b": "gemma3-4b",
    "qwen2.5-coder-7b": "mistral-7b",
    "codegemma-7b": "ministral-3.3b",
}

TIMEOUT = 60  # segundos por execução

_GMP_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"](?:gmp|gmpxx)\.h[>\"]", re.MULTILINE)
_OPENMP_RE = re.compile(r"^\s*#\s*(?:include\s*[<\"']omp\.h[>\"']|pragma\s+omp\b)", re.MULTILINE)
_GMP_MISSING_RE = re.compile(
    r"(?:gmpxx?\.h\s*:.*(?:No such file|Arquivo ou diret|not found))|(?:cannot find -lgmp(?:xx)?)",
    re.IGNORECASE,
)

# Remove comentários Java preservando strings e literais de char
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

    # Se há múltiplas classes package-private, escolhe a que contém main()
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
        # diff e cmp retornam 0 (iguais), 1 (diferentes), >=2 ou negativo (erro do utilitário)
        if resultado.returncode in (0, 1):
            return (resultado.returncode == 0), ""

    # Fallback puro em Python caso diff/cmp não estejam no PATH ou falhem ao executar
    if tool == "cmp":
        return filecmp.cmp(saida_path, ref_path, shallow=False), ""

    with open(saida_path, encoding="utf-8", errors="replace") as f_out, open(
        ref_path, encoding="utf-8", errors="replace"
    ) as f_ref:
        return (f_out.read().splitlines() == f_ref.read().splitlines()), ""


def valida_cpp(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    bin_name = "prog.exe" if sys.platform == "win32" else "prog"
    binario = os.path.join(tmpdir, bin_name)
    cmd = build_cpp_compile_command(src, binario, problema=problema)
    comp = subprocess.run(cmd, capture_output=True, text=True)
    if comp.returncode != 0:
        return "nao", "-", "-", _format_cpp_compile_error(comp.stderr)

    saida_path = os.path.join(tmpdir, "output.txt")
    try:
        with open(saida_path, "wb") as f:
            exe = subprocess.run(
                [binario, n],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.PIPE,
                timeout=TIMEOUT,
            )
    except subprocess.TimeoutExpired:
        return "sim", "nao", "-", f"timeout ({TIMEOUT}s)"
    if exe.returncode != 0:
        return "sim", "nao", "-", trunca(exe.stderr.decode(errors="replace"))

    ok, _ = compara(saida_path, ref_path, tool)
    return "sim", "sim", ("sim" if ok else "nao"), ""


def valida_java(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    _ = problema
    with open(src, encoding="utf-8", errors="replace") as f:
        codigo = f.read()

    classe, _is_public = extract_java_main_class(codigo)
    if not classe:
        return "nao", "-", "-", "nenhuma classe Java encontrada"

    java_path = os.path.join(tmpdir, f"{classe}.java")
    shutil.copy(src, java_path)
    comp = subprocess.run(
        ["javac", *JAVA_COMPILE_FLAGS, java_path],
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        return "nao", "-", "-", f"erro de compilacao: {trunca(comp.stderr)}"

    saida_path = os.path.join(tmpdir, "output.txt")
    try:
        with open(saida_path, "wb") as f:
            exe = subprocess.run(
                ["java", "-cp", tmpdir, classe, n],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.PIPE,
                timeout=TIMEOUT,
            )
    except subprocess.TimeoutExpired:
        return "sim", "nao", "-", f"timeout ({TIMEOUT}s)"
    if exe.returncode != 0:
        return "sim", "nao", "-", trunca(exe.stderr.decode(errors="replace"))

    ok, _ = compara(saida_path, ref_path, tool)
    return "sim", "sim", ("sim" if ok else "nao"), ""


def valida_python(
    src: str,
    n: str,
    ref_path: str,
    tool: str,
    tmpdir: str,
    problema: str | None = None,
) -> tuple[str, str, str, str]:
    _ = problema
    import py_compile

    try:
        py_compile.compile(src, doraise=True)
        compilou = "sim(sintaxe)"
    except py_compile.PyCompileError as e:
        return "nao", "-", "-", trunca(str(e))

    saida_path = os.path.join(tmpdir, "output.txt")
    try:
        with open(saida_path, "wb") as f:
            exe = subprocess.run(
                [sys.executable, *PYTHON_RUN_FLAGS, src, n],
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.PIPE,
                timeout=TIMEOUT,
            )
    except subprocess.TimeoutExpired:
        return compilou, "nao", "-", f"timeout ({TIMEOUT}s)"
    if exe.returncode != 0:
        return compilou, "nao", "-", trunca(exe.stderr.decode(errors="replace"))

    ok, _ = compara(saida_path, ref_path, tool)
    return compilou, "sim", ("sim" if ok else "nao"), ""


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


def check_env() -> dict[str, bool]:
    status = {
        "g++": shutil.which("g++") is not None,
        "gmp (gmpxx.h + -lgmpxx -lgmp)": check_gmp_available(),
        "javac": shutil.which("javac") is not None,
        "java": shutil.which("java") is not None,
        "python": True,
        "diff": shutil.which("diff") is not None,
        "cmp": shutil.which("cmp") is not None,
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
    return status


def processa(problema: str) -> None:
    if problema not in VALIDACAO:
        print(f"!! sem parametros de validacao para '{problema}', pulando")
        return

    cfg = VALIDACAO[problema]
    ref_path = os.path.join(REF_DIR, cfg["ref"])
    codigo_dir = os.path.join(BASE_DIR, "codigo-final", problema)
    if not os.path.isdir(codigo_dir):
        print(f"!! {codigo_dir} nao existe, pulando")
        return

    linhas = []
    for modelo_codigo in sorted(os.listdir(codigo_dir)):
        modelo_prompt = PAREADO.get(modelo_codigo, "?")
        modelo_dir = os.path.join(codigo_dir, modelo_codigo)
        if not os.path.isdir(modelo_dir):
            continue
        for raiz, _dirs, arquivos in os.walk(modelo_dir):
            for nome in arquivos:
                ext = nome.rsplit(".", 1)[-1]
                if nome != f"{problema}.{ext}" or ext not in VALIDADORES:
                    continue
                caminho = os.path.join(raiz, nome)
                rel = os.path.relpath(raiz, modelo_dir)  # estrategia/temp_X
                estrategia, temp_dir = rel.split(os.sep)
                temperatura = temp_dir.replace("temp_", "")
                linguagem = EXT_TO_LANG[ext]

                print(f">> {problema}/{modelo_codigo}/{estrategia}/{temperatura}/{linguagem}")
                with tempfile.TemporaryDirectory() as tmpdir:
                    compilou, executou, diff_correto, motivo = VALIDADORES[ext](
                        caminho, cfg["N"], ref_path, cfg["tool"], tmpdir, problema=problema
                    )

                linhas.append({
                    "algoritmo": problema,
                    "modelo_prompt": modelo_prompt,
                    "modelo_codigo": modelo_codigo,
                    "estrategia": estrategia,
                    "temperatura": temperatura,
                    "linguagem": linguagem,
                    "compilou": compilou,
                    "executou": executou,
                    "diff_correto": diff_correto,
                    "motivo_falha": motivo,
                })

    os.makedirs(OUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUT_DIR, f"avaliacao_codigo_{problema}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "algoritmo", "modelo_prompt", "modelo_codigo", "estrategia", "temperatura",
            "linguagem", "compilou", "executou", "diff_correto", "motivo_falha",
        ])
        writer.writeheader()
        writer.writerows(linhas)

    corretos = sum(1 for l in linhas if l["diff_correto"] == "sim")
    print(f"{problema}: {corretos}/{len(linhas)} corretos -> {csv_path}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Verifica compiladores, utilitários (diff/cmp) e biblioteca GMP no ambiente",
    )
    parser.add_argument(
        "problemas",
        nargs="*",
        help="Problemas CLBG a validar (ex.: binary-trees mandelbrot pidigits fasta)",
    )
    args = parser.parse_args(argv)

    if args.check_env:
        status = check_env()
        core_ok = all(status[k] for k in ("g++", "javac", "java", "python"))
        return 0 if core_ok else 1

    if not args.problemas:
        parser.print_help()
        return 1

    for p in args.problemas:
        processa(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
