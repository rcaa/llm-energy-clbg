/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Isaac Gouy / Oleg Mazurov
 * (Anderson/Rettig permutation order).
 */

public final class fannkuchredux {
    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 7;
        int[] perm = new int[n];
        int[] perm1 = new int[n];
        int[] count = new int[n];

        for (int i = 0; i < n; i++) {
            perm1[i] = i;
        }

        int maxFlips = 0;
        int checksum = 0;
        int permCount = 0;
        int r = n;

        while (true) {
            while (r != 1) {
                count[r - 1] = r;
                r--;
            }

            int flips = 0;
            if (perm1[0] != 0) {
                System.arraycopy(perm1, 0, perm, 0, n);
                int k;
                while ((k = perm[0]) != 0) {
                    int lo = 0;
                    int hi = k;
                    while (lo < hi) {
                        int tmp = perm[lo];
                        perm[lo] = perm[hi];
                        perm[hi] = tmp;
                        lo++;
                        hi--;
                    }
                    flips++;
                }
                if (flips > maxFlips) {
                    maxFlips = flips;
                }
            }

            checksum += ((permCount & 1) == 0) ? flips : -flips;

            while (true) {
                if (r == n) {
                    System.out.println(checksum);
                    System.out.println("Pfannkuchen(" + n + ") = " + maxFlips);
                    return;
                }
                int perm0 = perm1[0];
                for (int i = 0; i < r; i++) {
                    perm1[i] = perm1[i + 1];
                }
                perm1[r] = perm0;
                if (--count[r] > 0) {
                    break;
                }
                r++;
            }
            permCount++;
        }
    }
}
