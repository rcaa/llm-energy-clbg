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

        // Perform exactly 10 iterations of v = A^T A * u followed by u = A^T A * v
        for (int iter = 0; iter < 10; iter++) {
            mult_ATAv(N, u, v, tmp);
            mult_ATAv(N, v, u, tmp);
        }

        // Calculate vBv and vv
        double vBv = 0.0;
        double vv = 0.0;
        for (int i = 0; i < N; i++) {
            vBv += u[i] * v[i];
            vv += v[i] * v[i];
        }

        // Calculate and print the result
        double result = Math.sqrt(vBv / vv);
        System.out.printf(Locale.US, "%.9f%n", result);
    }

    // Matrix-vector multiplication: (A * u)[i] = sum_{j=0}^{N-1} eval_A(i, j) * u[j]
    public static void mult_A(int N, double[] u, double[] v) {
        for (int i = 0; i < N; i++) {
            v[i] = 0.0;
            for (int j = 0; j < N; j++) {
                v[i] += eval_A(i, j) * u[j];
            }
        }
    }

    // Matrix-vector multiplication: (A^T * u)[i] = sum_{j=0}^{N-1} eval_A(j, i) * u[j]
    public static void mult_AT(int N, double[] u, double[] v) {
        for (int i = 0; i < N; i++) {
            v[i] = 0.0;
            for (int j = 0; j < N; j++) {
                v[i] += eval_A(j, i) * u[j];
            }
        }
    }

    // Matrix-vector multiplication: (A^T A * u)[i] = A^T * (A * u)
    public static void mult_ATAv(int N, double[] u, double[] v, double[] tmp) {
        mult_A(N, u, tmp);
        mult_AT(N, tmp, v);
    }

    // Evaluate the matrix entry A(i, j)
    public static double eval_A(int i, int j) {
        int k = (i + j) * (i + j + 1) / 2 + i + 1;
        return 1.0 / k;
    }
}
