# The Computer Language Benchmarks Game
# https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
#
# Baseline reference implementation adapted from Greg Buchholz & Daniel Nanz.

import sys


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    write = sys.stdout.buffer.write
    write(f"P4\n{n} {n}\n".encode("ascii"))

    inv_n = 2.0 / n
    row = bytearray((n + 7) // 8)
    for y in range(n):
        ci = y * inv_n - 1.0
        byte_acc = 0
        bit_num = 0
        idx = 0
        for x in range(n):
            cr = x * inv_n - 1.5
            zr = zi = tr = ti = 0.0
            for _ in range(50):
                zi = 2.0 * zr * zi + ci
                zr = tr - ti + cr
                tr = zr * zr
                ti = zi * zi
                if tr + ti > 4.0:
                    break
            byte_acc = (byte_acc << 1) | (1 if tr + ti <= 4.0 else 0)
            bit_num += 1
            if bit_num == 8:
                row[idx] = byte_acc
                idx += 1
                byte_acc = 0
                bit_num = 0
        if bit_num > 0:
            row[idx] = byte_acc << (8 - bit_num)
        write(row)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
