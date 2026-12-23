/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Isaac Gouy (Gibbons spigot).
 */

import java.math.BigInteger;

public final class pidigits {
    private static final BigInteger THREE = BigInteger.valueOf(3);
    private static final BigInteger FOUR = BigInteger.valueOf(4);
    private static final BigInteger TEN = BigInteger.TEN;

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 30;
        BigInteger q = BigInteger.ONE;
        BigInteger r = BigInteger.ZERO;
        BigInteger t = BigInteger.ONE;

        int k = 0;
        int i = 0;
        StringBuilder line = new StringBuilder(10);

        while (i < n) {
            k++;
            BigInteger k2 = BigInteger.valueOf(2L * k + 1L);
            r = r.add(q.shiftLeft(1)).multiply(k2);
            t = t.multiply(k2);
            q = q.multiply(BigInteger.valueOf(k));
            if (q.compareTo(r) > 0) {
                continue;
            }
            BigInteger d = q.multiply(THREE).add(r).divide(t);
            if (!d.equals(q.multiply(FOUR).add(r).divide(t))) {
                continue;
            }
            line.append(d.intValue());
            i++;
            if (line.length() == 10) {
                System.out.printf("%s\t:%d\n", line.toString(), i);
                line.setLength(0);
            }
            q = q.multiply(TEN);
            r = r.subtract(t.multiply(d)).multiply(TEN);
        }

        if (line.length() > 0) {
            System.out.printf("%-10s\t:%d\n", line.toString(), i);
        }
    }
}
