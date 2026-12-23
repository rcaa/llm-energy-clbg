# The Computer Language Benchmarks Game
# https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
#
# Baseline reference implementation adapted from Antoine Pitrou,
# Dominique Wahli, and Heinrich Acker.

import sys


def make_tree(depth):
    if depth == 0:
        return None, None
    depth -= 1
    return make_tree(depth), make_tree(depth)


def check_tree(node):
    left, right = node
    if left is None:
        return 1
    return 1 + check_tree(left) + check_tree(right)


def main():
    min_depth = 4
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    max_depth = max(min_depth + 2, n)
    stretch_depth = max_depth + 1

    print(f"stretch tree of depth {stretch_depth}\t check: {check_tree(make_tree(stretch_depth))}")

    long_lived_tree = make_tree(max_depth)
    iterations = 1 << max_depth
    for depth in range(min_depth, stretch_depth, 2):
        check = 0
        for _ in range(iterations):
            check += check_tree(make_tree(depth))
        print(f"{iterations}\t trees of depth {depth}\t check: {check}")
        iterations //= 4

    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")


if __name__ == "__main__":
    main()
