#!/usr/bin/env python3
"""
Preparação de prompts e extração robusta de código-fonte a partir de respostas
da API local do Ollama (para C++, Java e Python).

Resolve os principais modos de falha da extração anterior baseada em awk:
- Blocos de raciocínio (<think>...</think>) antes da resposta final;
- Múltiplos blocos cercados (ex.: snippet bash/exemplo antes do código real);
- Cercas indentadas, cercas com til (~~~) ou cercas não fechadas por truncamento;
- Respostas de código puro sem cercas Markdown;
- Respostas contendo apenas prosa Markdown (detectadas explicitamente em vez de
  serem gravadas silenciosamente como código-fonte).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import textwrap
from dataclasses import dataclass
from typing import Any

LANG_CONFIG: dict[str, dict[str, Any]] = {
    "cpp": {
        "display": "C++",
        "fence_tag": "cpp",
        "aliases": {"cpp", "c++", "cxx", "cc", "hpp", "c"},
    },
    "java": {
        "display": "Java",
        "fence_tag": "java",
        "aliases": {"java"},
    },
    "python": {
        "display": "Python",
        "fence_tag": "python",
        "aliases": {"python", "py", "python3"},
    },
}

NON_CODE_TAGS = {
    "bash",
    "sh",
    "shell",
    "zsh",
    "console",
    "cmd",
    "powershell",
    "ps1",
    "text",
    "txt",
    "plaintext",
    "output",
    "stdout",
    "markdown",
    "md",
    "diff",
    "json",
    "yaml",
    "yml",
    "csv",
    "xml",
    "toml",
    "ini",
    "makefile",
}

THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
PROMPT_STRUCTURE_RE = re.compile(r"^#{1,6}\s*Prompt Structure\b", flags=re.IGNORECASE | re.MULTILINE)
FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$")


@dataclass
class CodeBlock:
    index: int
    lang: str
    code: str
    closed: bool


@dataclass
class ExtractionResult:
    status: str  # "ok" | "no_code_found"
    method: str  # "fenced_lang_match" | "fenced_untagged" | "fenced_fallback" | "raw_code" | "none"
    code: str
    blocks_found: int
    selected_block_index: int | None
    selected_block_lang: str | None
    selected_block_closed: bool | None
    had_think_block: bool


def strip_think_blocks(text: str) -> tuple[str, bool]:
    """Remove blocos <think>...</think> (e <think> truncado sem fechamento)."""
    had_think = False
    cleaned, count = THINK_CLOSED_RE.subn("", text)
    if count > 0:
        had_think = True
    cleaned2, count2 = THINK_OPEN_RE.subn("", cleaned)
    if count2 > 0:
        had_think = True
    return cleaned2.strip(), had_think


def normalize_lang(lang: str) -> str:
    key = lang.strip().lower()
    for canonical, cfg in LANG_CONFIG.items():
        if key == canonical or key in cfg["aliases"]:
            return canonical
    raise ValueError(f"Linguagem não suportada: {lang!r}. Use: {', '.join(LANG_CONFIG)}")


def prepare_prompt(raw_prompt: str, lang: str) -> tuple[str, str]:
    """
    Limpa o prompt aprovado (remove <think> e preâmbulo antes de
    '### Prompt Structure') e retorna (system_prompt, user_prompt).
    """
    canonical = normalize_lang(lang)
    cfg = LANG_CONFIG[canonical]

    cleaned, _ = strip_think_blocks(raw_prompt)
    match = PROMPT_STRUCTURE_RE.search(cleaned)
    if match:
        cleaned = cleaned[match.start():].strip()

    system_prompt = (
        f"You are an expert {cfg['display']} programmer. "
        f"Implement a complete, self-contained, runnable {cfg['display']} program "
        "that strictly follows every requirement in the prompt. "
        f"Return your final solution inside a single fenced Markdown code block "
        f"using ```{cfg['fence_tag']} ... ```. "
        "Do not omit code, do not leave placeholders, and do not add extra code blocks."
    )

    output_reminder = (
        f"\n\n---\nOutput Instructions:\n"
        f"Provide the complete, standalone {cfg['display']} implementation inside a single "
        f"```{cfg['fence_tag']} code block. Ensure it compiles and runs without placeholders."
    )
    return system_prompt, cleaned + output_reminder


def parse_fenced_blocks(text: str) -> list[CodeBlock]:
    """Extrai todos os blocos cercados (``` ou ~~~), inclusive indentados ou truncados."""
    blocks: list[CodeBlock] = []
    lines = text.splitlines()

    in_block = False
    fence_char = ""
    fence_len = 0
    block_lang = ""
    buf: list[str] = []

    for line in lines:
        if not in_block:
            m = FENCE_LINE_RE.match(line)
            if m:
                fence_seq, info = m.group(1), m.group(2).strip()
                in_block = True
                fence_char = fence_seq[0]
                fence_len = len(fence_seq)
                # Pega apenas o primeiro token do info string (ex.: "python title=..." -> "python")
                token = info.split()[0].strip().lower() if info else ""
                # Remove pontuação lateral ocasional (ex.: "`python`")
                block_lang = token.strip("`\"':;,.")
                buf = []
        else:
            stripped = line.strip()
            if (
                stripped
                and len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            ):
                code = textwrap.dedent("\n".join(buf)).strip("\n")
                blocks.append(
                    CodeBlock(
                        index=len(blocks),
                        lang=block_lang,
                        code=code,
                        closed=True,
                    )
                )
                in_block = False
                buf = []
            else:
                buf.append(line)

    # Se o modelo foi truncado por num_predict antes de fechar a cerca
    if in_block:
        code = textwrap.dedent("\n".join(buf)).strip("\n")
        if code.strip():
            blocks.append(
                CodeBlock(
                    index=len(blocks),
                    lang=block_lang,
                    code=code,
                    closed=False,
                )
            )

    return blocks


def _looks_like_cpp(code: str) -> int:
    score = 0
    if re.search(r"^\s*#\s*include\s*[<\"][^>\"]+[>\"]", code, re.MULTILINE):
        score += 4
    if re.search(r"\bint\s+main\s*\(", code):
        score += 4
    if re.search(r"\b(std::|using\s+namespace\s+std|printf|cout|cin|vector<)", code):
        score += 2
    if code.count(";") >= 3 and "{" in code and "}" in code:
        score += 2
    return score


def _looks_like_java(code: str) -> int:
    score = 0
    if re.search(r"\bpublic\s+static\s+void\s+main\s*\(", code):
        score += 5
    if re.search(r"\b(public\s+)?class\s+\w+", code):
        score += 3
    if re.search(r"^\s*import\s+java\.", code, re.MULTILINE):
        score += 3
    if code.count(";") >= 3 and "{" in code and "}" in code:
        score += 2
    return score


def _looks_like_python(code: str) -> int:
    stripped = code.strip()
    if not stripped:
        return 0
    # Se o texto inteiro analisa como AST Python válido e contém estruturas de código reais
    try:
        tree = ast.parse(stripped)
        has_real_stmt = any(
            isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.For,
                    ast.While,
                    ast.If,
                    ast.Assign,
                    ast.AugAssign,
                    ast.AnnAssign,
                ),
            )
            for node in tree.body
        )
        if has_real_stmt:
            return 8
    except SyntaxError:
        pass

    # Fallback heurístico para Python truncado (ex.: cortado por num_predict)
    score = 0
    if re.search(r"^\s*(import|from)\s+\w+", stripped, re.MULTILINE):
        score += 3
    if re.search(r"^\s*def\s+\w+\s*\(", stripped, re.MULTILINE):
        score += 4
    if re.search(r"\bsys\.argv\b|\bprint\s*\(|\bif\s+__name__\s*==", stripped):
        score += 2
    return score


def language_plausibility_score(code: str, canonical_lang: str) -> int:
    """Retorna pontuação heurística de quanto `code` se parece com código na linguagem."""
    if not code.strip():
        return 0
    # Penaliza prosa Markdown óbvia (listas de títulos em negrito, headings)
    prose_lines = sum(
        1
        for ln in code.splitlines()
        if re.match(r"^\s*(\*\*|#{1,6}\s|\d+\.\s+\*\*|-\s+\*\*)", ln)
    )
    total_non_empty = sum(1 for ln in code.splitlines() if ln.strip())
    if total_non_empty > 0 and prose_lines / total_non_empty >= 0.3:
        return 0

    if canonical_lang == "cpp":
        return _looks_like_cpp(code)
    if canonical_lang == "java":
        return _looks_like_java(code)
    if canonical_lang == "python":
        return _looks_like_python(code)
    return 0


def _block_sort_key(block: CodeBlock, canonical_lang: str) -> tuple[int, int, int, int]:
    """
    Ordena blocos candidatos:
    1. Maior plausibilidade estrutural na linguagem alvo (ex.: contém main / def / #include)
    2. Bloco fechado tem leve prioridade sobre bloco vazio/curto truncado se plausibilidade igual
    3. Maior número de linhas não vazias (evita escolher snippet curto em vez do programa completo)
    4. Índice maior (em respostas CoT, o programa final geralmente aparece por último)
    """
    plausibility = language_plausibility_score(block.code, canonical_lang)
    non_empty_lines = sum(1 for ln in block.code.splitlines() if ln.strip())
    return (
        1 if plausibility >= 4 else 0,
        plausibility,
        non_empty_lines,
        block.index,
    )


def extract_code(raw_response: str, lang: str) -> ExtractionResult:
    """Extrai o código-fonte mais provável da resposta do modelo."""
    canonical = normalize_lang(lang)
    aliases = LANG_CONFIG[canonical]["aliases"]

    cleaned, had_think = strip_think_blocks(raw_response)
    blocks = [b for b in parse_fenced_blocks(cleaned) if b.code.strip()]

    if blocks:
        # 1) Prioridade máxima: blocos explicitamente marcados com a linguagem alvo
        lang_matched = [b for b in blocks if b.lang in aliases]
        if lang_matched:
            chosen = max(lang_matched, key=lambda b: _block_sort_key(b, canonical))
            return ExtractionResult(
                status="ok",
                method="fenced_lang_match",
                code=chosen.code,
                blocks_found=len(blocks),
                selected_block_index=chosen.index,
                selected_block_lang=chosen.lang or None,
                selected_block_closed=chosen.closed,
                had_think_block=had_think,
            )

        # 2) Blocos sem tag de linguagem que parecem código real na linguagem alvo
        untagged = [b for b in blocks if not b.lang]
        plausible_untagged = [
            b for b in untagged if language_plausibility_score(b.code, canonical) >= 3
        ]
        if plausible_untagged:
            chosen = max(plausible_untagged, key=lambda b: _block_sort_key(b, canonical))
            return ExtractionResult(
                status="ok",
                method="fenced_untagged",
                code=chosen.code,
                blocks_found=len(blocks),
                selected_block_index=chosen.index,
                selected_block_lang=None,
                selected_block_closed=chosen.closed,
                had_think_block=had_think,
            )

        # 3) Blocos que não são de tags utilitárias (bash/text/output) e têm sinais da linguagem
        other_code = [
            b
            for b in blocks
            if b.lang not in NON_CODE_TAGS
            and language_plausibility_score(b.code, canonical) >= 3
        ]
        if other_code:
            chosen = max(other_code, key=lambda b: _block_sort_key(b, canonical))
            return ExtractionResult(
                status="ok",
                method="fenced_fallback",
                code=chosen.code,
                blocks_found=len(blocks),
                selected_block_index=chosen.index,
                selected_block_lang=chosen.lang or None,
                selected_block_closed=chosen.closed,
                had_think_block=had_think,
            )

    # 4) Sem bloco cercado utilizável: verifica se a resposta inteira é código cru válido
    if language_plausibility_score(cleaned, canonical) >= 4:
        return ExtractionResult(
            status="ok",
            method="raw_code",
            code=cleaned,
            blocks_found=len(blocks),
            selected_block_index=None,
            selected_block_lang=None,
            selected_block_closed=None,
            had_think_block=had_think,
        )

    # 5) Falha explícita: resposta contém apenas prosa/explicação sem código
    return ExtractionResult(
        status="no_code_found",
        method="none",
        code="",
        blocks_found=len(blocks),
        selected_block_index=None,
        selected_block_lang=None,
        selected_block_closed=None,
        had_think_block=had_think,
    )


def failure_marker(lang: str, reason: str = "no code block found in model response") -> str:
    """
    Marcador intencionalmente inválido em C++, Java e Python para que
    validar_codigo.py registre falha de compilação com causa explícita em vez
    de erro confuso de prosa Markdown ou falso positivo sintático em Python.
    """
    _ = normalize_lang(lang)
    return f"EXTRACTION_FAILED: {reason}"


def cmd_build_request(args: argparse.Namespace) -> int:
    with open(args.prompt_file, encoding="utf-8", errors="replace") as f:
        raw_prompt = f.read()

    system_prompt, user_prompt = prepare_prompt(raw_prompt, args.lang)
    payload = {
        "model": args.model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=True))
    return 0


def cmd_process_response(args: argparse.Namespace) -> int:
    raw_json_str = sys.stdin.read()
    try:
        api_data = json.loads(raw_json_str)
    except json.JSONDecodeError as exc:
        sys.stderr.write(f"ERRO: resposta da API não é JSON válido: {exc}\n")
        return 1

    if api_data.get("error"):
        sys.stderr.write(f"ERRO da API do Ollama: {api_data['error']}\n")
        return 1

    raw_response = api_data.get("response", "")
    result = extract_code(raw_response, args.lang)

    if args.raw_out:
        with open(args.raw_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(raw_response)

    code_to_write = (
        result.code
        if result.status == "ok"
        else failure_marker(args.lang, "no code block found in model response")
    )
    with open(args.code_out, "w", encoding="utf-8", newline="\n") as f:
        f.write(code_to_write.rstrip("\n") + "\n")

    meta = {
        "model": api_data.get("model"),
        "lang": normalize_lang(args.lang),
        "extraction_status": result.status,
        "extraction_method": result.method,
        "blocks_found": result.blocks_found,
        "selected_block_index": result.selected_block_index,
        "selected_block_lang": result.selected_block_lang,
        "selected_block_closed": result.selected_block_closed,
        "had_think_block": result.had_think_block,
        "done": api_data.get("done"),
        "done_reason": api_data.get("done_reason"),
        "prompt_eval_count": api_data.get("prompt_eval_count"),
        "eval_count": api_data.get("eval_count"),
        "total_duration_ns": api_data.get("total_duration"),
        "raw_response_chars": len(raw_response),
        "extracted_code_chars": len(result.code),
    }

    if args.meta_out:
        with open(args.meta_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
            f.write("\n")

    if result.status != "ok":
        sys.stderr.write(
            f"   [AVISO] Nenhum código válido encontrado ({result.blocks_found} bloco(s) cercado(s)); "
            f"resposta bruta salva em {args.raw_out or '(não configurada)'}.\n"
        )
    elif result.selected_block_closed is False or api_data.get("done_reason") == "length":
        sys.stderr.write(
            "   [AVISO] Resposta possivelmente truncada (bloco não fechado ou done_reason=length).\n"
        )

    return 0


def cmd_reextract(args: argparse.Namespace) -> int:
    with open(args.raw_in, encoding="utf-8", errors="replace") as f:
        raw_response = f.read()

    result = extract_code(raw_response, args.lang)
    code_to_write = (
        result.code
        if result.status == "ok"
        else failure_marker(args.lang, "no code block found in model response")
    )
    if args.code_out:
        with open(args.code_out, "w", encoding="utf-8", newline="\n") as f:
            f.write(code_to_write.rstrip("\n") + "\n")
    else:
        sys.stdout.write(code_to_write.rstrip("\n") + "\n")

    if args.meta_out:
        meta = {
            "lang": normalize_lang(args.lang),
            "extraction_status": result.status,
            "extraction_method": result.method,
            "blocks_found": result.blocks_found,
            "selected_block_index": result.selected_block_index,
            "selected_block_lang": result.selected_block_lang,
            "selected_block_closed": result.selected_block_closed,
            "had_think_block": result.had_think_block,
            "raw_response_chars": len(raw_response),
            "extracted_code_chars": len(result.code),
        }
        with open(args.meta_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
            f.write("\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_req = sub.add_parser("build-request", help="Prepara o payload JSON para /api/generate")
    p_req.add_argument("--model", required=True, help="Nome do modelo no Ollama")
    p_req.add_argument("--lang", required=True, help="Linguagem alvo (cpp, java, python)")
    p_req.add_argument("--prompt-file", required=True, help="Caminho do prompt aprovado")
    p_req.set_defaults(func=cmd_build_request)

    p_proc = sub.add_parser("process-response", help="Processa JSON de /api/generate via stdin")
    p_proc.add_argument("--lang", required=True, help="Linguagem alvo (cpp, java, python)")
    p_proc.add_argument("--code-out", required=True, help="Arquivo de saída do código extraído")
    p_proc.add_argument("--raw-out", help="Arquivo para salvar a resposta bruta do modelo")
    p_proc.add_argument("--meta-out", help="Arquivo JSON para salvar metadados da extração")
    p_proc.set_defaults(func=cmd_process_response)

    p_re = sub.add_parser("reextract", help="Reexecuta extração a partir de um arquivo .raw.txt")
    p_re.add_argument("--lang", required=True, help="Linguagem alvo (cpp, java, python)")
    p_re.add_argument("--raw-in", required=True, help="Arquivo de resposta bruta")
    p_re.add_argument("--code-out", help="Arquivo de saída (omitir para stdout)")
    p_re.add_argument("--meta-out", help="Arquivo JSON para metadados da extração")
    p_re.set_defaults(func=cmd_reextract)

    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
