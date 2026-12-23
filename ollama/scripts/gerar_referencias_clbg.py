#!/usr/bin/env python3
"""
Gera e verifica arquivos de referência de casos de borda para os 4 problemas
do Computer Language Benchmarks Game (CLBG) usados no estudo.

Antes de gravar ou validar qualquer caso de borda, cada oráculo é conferido
byte a byte contra a saída oficial do CLBG em judge/reference-outputs/.

Uso:
  python3 scripts/gerar_referencias_clbg.py           # gera/atualiza edge-cases/
  python3 scripts/gerar_referencias_clbg.py --verify  # valida arquivos existentes
"""
from __future__ import annotations

import argparse
import math
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ollama/
REF_DIR = os.path.join(BASE_DIR, "judge", "reference-outputs")
EDGE_DIR = os.path.join(REF_DIR, "edge-cases")

# -------------------------- Oráculos CLBG exatos --------------------------


def oracle_binary_trees(n: int) -> bytes:
    """Oráculo oficial do CLBG binary-trees."""
    def make_tree(depth: int):
        if depth > 0:
            return (make_tree(depth - 1), make_tree(depth - 1))
        return (None, None)

    def check_tree(node) -> int:
        left, right = node
        if left is None:
            return 1
        return 1 + check_tree(left) + check_tree(right)

    min_depth = 4
    max_depth = max(min_depth + 2, n)
    stretch_depth = max_depth + 1

    lines = [f"stretch tree of depth {stretch_depth}\t check: {check_tree(make_tree(stretch_depth))}"]
    long_lived = make_tree(max_depth)

    for depth in range(min_depth, max_depth + 1, 2):
        iterations = 1 << (max_depth - depth + min_depth)
        check = 0
        for _ in range(iterations):
            check += check_tree(make_tree(depth))
        lines.append(f"{iterations}\t trees of depth {depth}\t check: {check}")

    lines.append(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived)}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def oracle_pidigits(n: int) -> bytes:
    """Oráculo oficial do CLBG pidigits (algoritmo spigot de Gibbons)."""
    q, r, t, k = 1, 0, 1, 0
    lines: list[str] = []
    buf: list[str] = []
    i = 0

    while i < n:
        k += 1
        k2 = 2 * k + 1
        r = (r + 2 * q) * k2
        t *= k2
        q *= k

        if q > r:
            continue

        d = (q * 3 + r) // t
        if d != (q * 4 + r) // t:
            continue

        buf.append(str(d))
        i += 1
        if len(buf) == 10:
            lines.append(f"{''.join(buf)}\t:{i}")
            buf = []

        q *= 10
        r = (r - t * d) * 10

    if buf:
        lines.append(f"{''.join(buf):<10}\t:{i}")

    return ("\n".join(lines) + "\n").encode("utf-8")


def oracle_mandelbrot(n: int) -> bytes:
    """Oráculo oficial do CLBG mandelbrot (formato binário PBM P4)."""
    header = f"P4\n{n} {n}\n".encode("ascii")
    out = bytearray(header)
    limit = 4.0
    max_iter = 50
    inv_n = 2.0 / n

    for y in range(n):
        ci = y * inv_n - 1.0
        byte_acc = 0
        bit_num = 0
        for x in range(n):
            cr = x * inv_n - 1.5
            zr = 0.0
            zi = 0.0
            tr = 0.0
            ti = 0.0
            for _ in range(max_iter):
                zi = 2.0 * zr * zi + ci
                zr = tr - ti + cr
                tr = zr * zr
                ti = zi * zi
                if tr + ti > limit:
                    break
            byte_acc = (byte_acc << 1) | (1 if tr + ti <= limit else 0)
            bit_num += 1
            if bit_num == 8:
                out.append(byte_acc)
                byte_acc = 0
                bit_num = 0
        if bit_num > 0:
            byte_acc <<= (8 - bit_num)
            out.append(byte_acc)

    return bytes(out)


_ALU = (
    "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGA"
    "TCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACT"
    "AAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAG"
    "GCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCG"
    "CCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA"
)
_IUB = [
    ("a", 0.27), ("c", 0.12), ("g", 0.12), ("t", 0.27),
    ("B", 0.02), ("D", 0.02), ("H", 0.02), ("K", 0.02),
    ("M", 0.02), ("N", 0.02), ("R", 0.02), ("S", 0.02),
    ("V", 0.02), ("W", 0.02), ("Y", 0.02),
]
_HOMOSAPIENS = [
    ("a", 0.3029549426680),
    ("c", 0.1979883004921),
    ("g", 0.1975473066391),
    ("t", 0.3015094502008),
]


def oracle_fasta(n: int) -> bytes:
    """Oráculo oficial do CLBG fasta (LCG ingênuo, linhas de 60 chars)."""
    im = 139968
    ia = 3877
    ic = 29573
    seed = 42
    width = 60
    out: list[str] = []

    def repeat_fasta(header: str, seq: str, count: int) -> None:
        out.append(header)
        seq_len = len(seq)
        pos = 0
        rem = count
        while rem > 0:
            chunk = min(width, rem)
            line_chars = []
            for _ in range(chunk):
                line_chars.append(seq[pos])
                pos += 1
                if pos == seq_len:
                    pos = 0
            out.append("".join(line_chars))
            rem -= chunk

    def make_cumulative(table: list[tuple[str, float]]) -> list[tuple[str, float]]:
        cum = []
        acc = 0.0
        for ch, p in table:
            acc += p
            cum.append((ch, acc))
        return cum

    def random_fasta(header: str, table: list[tuple[str, float]], count: int) -> None:
        nonlocal seed
        out.append(header)
        cum = make_cumulative(table)
        rem = count
        while rem > 0:
            chunk = min(width, rem)
            line_chars = []
            for _ in range(chunk):
                seed = (seed * ia + ic) % im
                r = seed / im
                chosen = cum[-1][0]
                for ch, prob in cum:
                    if r < prob:
                        chosen = ch
                        break
                line_chars.append(chosen)
            out.append("".join(line_chars))
            rem -= chunk

    repeat_fasta(">ONE Homo sapiens alu", _ALU, n * 2)
    random_fasta(">TWO IUB ambiguity codes", _IUB, n * 3)
    random_fasta(">THREE Homo sapiens frequency", _HOMOSAPIENS, n * 5)
    return ("\n".join(out) + "\n").encode("utf-8")


def oracle_spectral_norm(n: int) -> bytes:
    """Oráculo oficial do CLBG spectral-norm (método das potências, 10 iterações)."""
    def eval_a(i: int, j: int) -> float:
        ij = i + j
        return 1.0 / (ij * (ij + 1) // 2 + i + 1)

    def eval_a_times_u(u: list[float]) -> list[float]:
        return [sum(eval_a(i, j) * u[j] for j in range(n)) for i in range(n)]

    def eval_at_times_u(u: list[float]) -> list[float]:
        return [sum(eval_a(j, i) * u[j] for j in range(n)) for i in range(n)]

    def eval_ata_times_u(u: list[float]) -> list[float]:
        return eval_at_times_u(eval_a_times_u(u))

    u = [1.0] * n
    v = [0.0] * n
    for _ in range(10):
        v = eval_ata_times_u(u)
        u = eval_ata_times_u(v)

    vbv = sum(u[i] * v[i] for i in range(n))
    vv = sum(v[i] * v[i] for i in range(n))
    return f"{math.sqrt(vbv / vv):.9f}\n".encode("utf-8")


def oracle_fannkuch_redux(n: int) -> bytes:
    """Oráculo oficial do CLBG fannkuch-redux (permutação Anderson/Rettig)."""
    perm1 = list(range(n))
    count = [0] * n
    max_flips = 0
    checksum = 0
    perm_count = 0
    r = n

    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1

        perm = perm1[:]
        flips = 0
        k = perm[0]
        while k != 0:
            perm[: k + 1] = perm[k::-1]
            flips += 1
            k = perm[0]

        if flips > max_flips:
            max_flips = flips
        checksum += flips if (perm_count % 2 == 0) else -flips
        perm_count += 1

        while True:
            if r == n:
                return f"{checksum}\nPfannkuchen({n}) = {max_flips}\n".encode("utf-8")
            perm0 = perm1[0]
            for i in range(r):
                perm1[i] = perm1[i + 1]
            perm1[r] = perm0
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1


ORACLES = {
    "binary-trees": oracle_binary_trees,
    "pidigits": oracle_pidigits,
    "mandelbrot": oracle_mandelbrot,
    "fasta": oracle_fasta,
    "spectral-norm": oracle_spectral_norm,
    "fannkuch-redux": oracle_fannkuch_redux,
}

CANONICAL_REFS = {
    "binary-trees": (10, "binarytrees-output.txt"),
    "pidigits": (30, "pidigits-output.txt"),
    "mandelbrot": (200, "mandelbrot-output.txt"),
    "fasta": (1000, "fasta-output.txt"),
    "spectral-norm": (100, "spectralnorm-output.txt"),
    "fannkuch-redux": (7, "fannkuchredux-output.txt"),
}

EDGE_CASES = {
    "binary-trees": [
        (4, "binary-trees-4.txt", "N < min_depth+2"),
        (7, "binary-trees-7.txt", "N impar"),
    ],
    "pidigits": [
        (27, "pidigits-27.txt", "nao multiplo de 10 (padding)"),
        (100, "pidigits-100.txt", "100 digitos (3 digitos no contador)"),
    ],
    "mandelbrot": [
        (13, "mandelbrot-13.pbm", "N nao divisivel por 8 (bit-padding)"),
        (64, "mandelbrot-64.pbm", "N pequeno multiplo de 8"),
    ],
    "fasta": [
        (25, "fasta-25.txt", "ultimas linhas parciais (50/75/125)"),
        (60, "fasta-60.txt", "multiplos exatos de 60 (120/180/300)"),
    ],
    "spectral-norm": [
        (1, "spectral-norm-1.txt", "matriz 1x1 (caso base)"),
        (10, "spectral-norm-10.txt", "N pequeno"),
    ],
    "fannkuch-redux": [
        (4, "fannkuch-redux-4.txt", "N pequeno (24 permutacoes)"),
        (8, "fannkuch-redux-8.txt", "N par (40320 permutacoes)"),
    ],
}


def verify_canonical_oracles(create_missing: bool = False) -> None:
    """Confere que cada oráculo reproduz byte a byte o arquivo oficial do CLBG."""
    for problema, (n, fname) in CANONICAL_REFS.items():
        ref_path = os.path.join(REF_DIR, fname)
        actual = ORACLES[problema](n)
        if not os.path.isfile(ref_path):
            if create_missing:
                os.makedirs(REF_DIR, exist_ok=True)
                with open(ref_path, "wb") as f:
                    f.write(actual)
                print(f"  [GERADO CANONICO] {fname} ({len(actual)} bytes) - {problema} N={n}")
                continue
            raise FileNotFoundError(f"Referência canônica ausente: {ref_path}")
        with open(ref_path, "rb") as f:
            expected = f.read().replace(b"\r\n", b"\n") if problema != "mandelbrot" else f.read()
        if actual != expected:
            raise AssertionError(
                f"Oráculo de '{problema}' divergiu da referência oficial {fname} "
                f"(esperado {len(expected)} bytes, obtido {len(actual)} bytes)"
            )


def generate_or_verify(verify_only: bool = False) -> int:
    verify_canonical_oracles(create_missing=not verify_only)
    print("Oráculos canônicos conferidos byte a byte contra judge/reference-outputs/: OK")

    os.makedirs(EDGE_DIR, exist_ok=True)
    mismatches = 0
    for problema, cases in EDGE_CASES.items():
        oracle = ORACLES[problema]
        for n, fname, desc in cases:
            dst = os.path.join(EDGE_DIR, fname)
            expected = oracle(n)
            if verify_only:
                if not os.path.isfile(dst):
                    print(f"  [FALTANDO] {fname} ({problema} N={n} - {desc})")
                    mismatches += 1
                    continue
                with open(dst, "rb") as f:
                    current = f.read()
                if problema != "mandelbrot":
                    current = current.replace(b"\r\n", b"\n")
                if current != expected:
                    print(f"  [DIVERGENTE] {fname} ({problema} N={n} - {desc})")
                    mismatches += 1
                else:
                    print(f"  [OK] {fname} ({problema} N={n} - {desc})")
            else:
                with open(dst, "wb") as f:
                    f.write(expected)
                print(f"  [GERADO] {fname} ({len(expected)} bytes) - {problema} N={n} ({desc})")

    return 1 if mismatches else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Apenas verifica se os arquivos de referência existem e batem com os oráculos",
    )
    args = parser.parse_args(argv)
    return generate_or_verify(verify_only=args.verify)


if __name__ == "__main__":
    raise SystemExit(main())
