/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Sebastien Loisel & Isaac Gouy.
 */

import java.util.Arrays;
import java.util.Locale;

public final class spectralnorm {
    private static double evalA(int i, int j) {
        return 1.0 / ((i + j) * (i + j + 1) / 2 + i + 1);
    }

    private static void multiplyAv(double[] v, double[] av) {
        int n = v.length;
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += evalA(i, j) * v[j];
            }
            av[i] = sum;
        }
    }

    private static void multiplyAtv(double[] v, double[] atv) {
        int n = v.length;
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int j = 0; j < n; j++) {
                sum += evalA(j, i) * v[j];
            }
            atv[i] = sum;
        }
    }

    private static void multiplyAtAv(double[] v, double[] atav, double[] tmp) {
        multiplyAv(v, tmp);
        multiplyAtv(tmp, atav);
    }

    public static void main(String[] args) {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 100;
        double[] u = new double[n];
        double[] v = new double[n];
        double[] tmp = new double[n];
        Arrays.fill(u, 1.0);

        for (int i = 0; i < 10; i++) {
            multiplyAtAv(u, v, tmp);
            multiplyAtAv(v, u, tmp);
        }

        double vBv = 0.0;
        double vv = 0.0;
        for (int i = 0; i < n; i++) {
            vBv += u[i] * v[i];
            vv += v[i] * v[i];
        }

        System.out.printf(Locale.US, "%.9f\n", Math.sqrt(vBv / vv));
    }
}
