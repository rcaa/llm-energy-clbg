# The Computer Language Benchmarks Game
# https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
#
# Baseline reference implementation adapted from Ian Osgood & Heinrich Acker.

import bisect
import sys

LINE_LENGTH = 60
IM = 139968
IA = 3877
IC = 29573

ALU = (
    b"GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGA"
    b"TCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACT"
    b"AAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAG"
    b"GCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCG"
    b"CCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA"
)

IUB = [
    ("a", 0.27), ("c", 0.12), ("g", 0.12), ("t", 0.27),
    ("B", 0.02), ("D", 0.02), ("H", 0.02), ("K", 0.02),
    ("M", 0.02), ("N", 0.02), ("R", 0.02), ("S", 0.02),
    ("V", 0.02), ("W", 0.02), ("Y", 0.02),
]

HOMOSAPIENS = [
    ("a", 0.3029549426680),
    ("c", 0.1979883004921),
    ("g", 0.1975473066391),
    ("t", 0.3015094502008),
]


def repeat_fasta(header, src, n, write):
    write(header)
    src_len = len(src)
    ext = src + src[:LINE_LENGTH]
    pos = 0
    while n > 0:
        m = LINE_LENGTH if n >= LINE_LENGTH else n
        write(ext[pos : pos + m] + b"\n")
        pos = (pos + m) % src_len
        n -= m


def random_fasta(header, table, n, seed, write):
    write(header)
    probs = []
    chars = []
    cp = 0.0
    for ch, p in table:
        cp += p
        probs.append(cp)
        chars.append(ord(ch))
    bisect_left = bisect.bisect_left
    inv_im = 1.0 / IM
    im = IM
    ia = IA
    ic = IC

    buf = bytearray()
    while n > 0:
        m = LINE_LENGTH if n >= LINE_LENGTH else n
        for _ in range(m):
            seed = (seed * ia + ic) % im
            buf.append(chars[bisect_left(probs, seed * inv_im)])
        buf.append(10)  # '\n'
        n -= m
        if len(buf) >= 65536:
            write(buf)
            buf.clear()
    if buf:
        write(buf)
    return seed


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    write = sys.stdout.buffer.write
    seed = 42
    repeat_fasta(b">ONE Homo sapiens alu\n", ALU, n * 2, write)
    seed = random_fasta(b">TWO IUB ambiguity codes\n", IUB, n * 3, seed, write)
    random_fasta(b">THREE Homo sapiens frequency\n", HOMOSAPIENS, n * 5, seed, write)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
