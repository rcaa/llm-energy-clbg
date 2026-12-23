/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Isaac Gouy / Oleg Mazurov
 * (Anderson/Rettig permutation order).
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char *argv[]) {
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 7);
    std::vector<int> perm(n), perm1(n), count(n);
    for (int i = 0; i < n; ++i) {
        perm1[i] = i;
    }

    int max_flips = 0;
    int checksum = 0;
    int perm_count = 0;
    int r = n;

    while (true) {
        while (r != 1) {
            count[r - 1] = r;
            --r;
        }

        int flips = 0;
        if (perm1[0] != 0) {
            for (int i = 0; i < n; ++i) {
                perm[i] = perm1[i];
            }
            int k;
            while ((k = perm[0]) != 0) {
                int lo = 0, hi = k;
                while (lo < hi) {
                    std::swap(perm[lo], perm[hi]);
                    ++lo;
                    --hi;
                }
                ++flips;
            }
            if (flips > max_flips) {
                max_flips = flips;
            }
        }

        checksum += ((perm_count & 1) == 0 ? flips : -flips);

        while (true) {
            if (r == n) {
                std::printf("%d\nPfannkuchen(%d) = %d\n", checksum, n, max_flips);
                return 0;
            }
            int perm0 = perm1[0];
            for (int i = 0; i < r; ++i) {
                perm1[i] = perm1[i + 1];
            }
            perm1[r] = perm0;
            if (--count[r] > 0) {
                break;
            }
            ++r;
        }
        ++perm_count;
    }
}
