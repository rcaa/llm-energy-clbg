/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Mehmet D. AKIN.
 */

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;

public final class fasta {
    private static final int LINE_LENGTH = 60;
    private static final int IM = 139968;
    private static final int IA = 3877;
    private static final int IC = 29573;

    private static int seed = 42;

    private static double nextRandom(double max) {
        seed = (seed * IA + IC) % IM;
        return max * seed / (double) IM;
    }

    private static final byte[] ALU = (
        "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGA"
        + "TCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACT"
        + "AAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAG"
        + "GCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCG"
        + "CCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA"
    ).getBytes(StandardCharsets.US_ASCII);

    private static final byte[] IUB_CHARS = "acgtBDHKMNRSVWY".getBytes(StandardCharsets.US_ASCII);
    private static final double[] IUB_PROBS = {
        0.27, 0.12, 0.12, 0.27,
        0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02
    };

    private static final byte[] HOMO_CHARS = "acgt".getBytes(StandardCharsets.US_ASCII);
    private static final double[] HOMO_PROBS = {
        0.3029549426680, 0.1979883004921, 0.1975473066391, 0.3015094502008
    };

    private static void makeCumulative(double[] probs) {
        double cp = 0.0;
        for (int i = 0; i < probs.length; i++) {
            cp += probs[i];
            probs[i] = cp;
        }
    }

    private static void makeRepeatFasta(String header, byte[] seq, int n, OutputStream out)
        throws IOException {
        out.write(header.getBytes(StandardCharsets.US_ASCII));
        byte[] extended = new byte[seq.length + LINE_LENGTH];
        System.arraycopy(seq, 0, extended, 0, seq.length);
        System.arraycopy(seq, 0, extended, seq.length, LINE_LENGTH);

        byte[] line = new byte[LINE_LENGTH + 1];
        int pos = 0;
        while (n > 0) {
            int m = Math.min(n, LINE_LENGTH);
            System.arraycopy(extended, pos, line, 0, m);
            line[m] = '\n';
            out.write(line, 0, m + 1);
            pos = (pos + m) % seq.length;
            n -= m;
        }
    }

    private static void makeRandomFasta(
        String header, byte[] chars, double[] probs, int n, OutputStream out
    ) throws IOException {
        out.write(header.getBytes(StandardCharsets.US_ASCII));
        byte[] line = new byte[LINE_LENGTH + 1];
        int last = probs.length - 1;
        while (n > 0) {
            int m = Math.min(n, LINE_LENGTH);
            for (int i = 0; i < m; i++) {
                double r = nextRandom(1.0);
                int j = 0;
                while (j < last && probs[j] < r) {
                    j++;
                }
                line[i] = chars[j];
            }
            line[m] = '\n';
            out.write(line, 0, m + 1);
            n -= m;
        }
    }

    public static void main(String[] args) throws IOException {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 1000;
        makeCumulative(IUB_PROBS);
        makeCumulative(HOMO_PROBS);

        BufferedOutputStream out = new BufferedOutputStream(System.out, 65536);
        makeRepeatFasta(">ONE Homo sapiens alu\n", ALU, n * 2, out);
        makeRandomFasta(">TWO IUB ambiguity codes\n", IUB_CHARS, IUB_PROBS, n * 3, out);
        makeRandomFasta(">THREE Homo sapiens frequency\n", HOMO_CHARS, HOMO_PROBS, n * 5, out);
        out.flush();
    }
}
