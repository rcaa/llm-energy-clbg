# The Computer Language Benchmarks Game
# https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
#
# Baseline reference implementation of pidigits (Gibbons unbounded spigot),
# with spec-compliant right padding for N not divisible by 10.

import sys


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    q, r, t, k = 1, 0, 1, 0
    i = 0
    buf = []
    write = sys.stdout.write

    while i < n:
        k += 1
        k2 = 2 * k + 1
        r = (r + (q << 1)) * k2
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
            write(f"{''.join(buf)}\t:{i}\n")
            buf.clear()
        q *= 10
        r = (r - t * d) * 10

    if buf:
        write(f"{''.join(buf):<10}\t:{i}\n")


if __name__ == "__main__":
    main()
