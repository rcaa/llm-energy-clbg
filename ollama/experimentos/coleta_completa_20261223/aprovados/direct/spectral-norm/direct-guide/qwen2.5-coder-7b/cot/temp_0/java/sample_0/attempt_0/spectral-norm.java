import java.util.Locale;

public class SpectralNorm {
    public static void main(String[] args) {
        int N = Integer.parseInt(args[0]);
        double[] u = new double[N];
        double[] v = new double[N];
        double[] tmp = new double[N];

        // Initialize vector u with all elements equal to 1.0
        for (int i = 0; i < N; i++) {
            u[i] = 1.0;
        }

        // Perform exactly 10 iterations
        for (int iter = 0; iter < 10; iter++) {
            // v = A^T A * u
            multAtAv(N, u, v);
            // u = A^T A * v
            multAtAv(N, v, u);
        }

        // Calculate vBv and vv
        double vBv = 0.0;
        double vv = 0.0;
        for (int i = 0; i < N; i++) {
            vBv += u[i] * v[i];
            vv += v[i] * v[i];
        }

        // Calculate the result
        double result = Math.sqrt(vBv / vv);

        // Print the result formatted to 9 decimal places
        System.out.printf(Locale.US, "%.9f%n", result);
    }

    // Helper method to compute A^T A * v
    private static void multAtAv(int N, double[] u, double[] v) {
        double[] tmp = new double[N];
        multAv(N, u, tmp);
        multAtu(N, tmp, v);
    }

    // Helper method to compute A * u
    private static void multAv(int N, double[] u, double[] v) {
        for (int i = 0; i < N; i++) {
            v[i] = 0.0;
            for (int j = 0; j < N; j++) {
                v[i] += evalA(i, j) * u[j];
            }
        }
    }

    // Helper method to compute A^T * u
    private static void multAtu(int N, double[] u, double[] v) {
        for (int i = 0; i < N; i++) {
            v[i] = 0.0;
            for (int j = 0; j < N; j++) {
                v[i] += evalA(j, i) * u[j];
            }
        }
    }

    // Helper method to compute A(i, j)
    private static double evalA(int i, int j) {
        int k = (i + j) * (i + j + 1) / 2 + i + 1;
        return 1.0 / k;
    }
}
