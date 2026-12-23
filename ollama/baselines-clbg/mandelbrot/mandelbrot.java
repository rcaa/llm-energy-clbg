/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Stefan Krause & Greg Buchholz.
 */

import java.io.BufferedOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

public final class mandelbrot {
    public static void main(String[] args) throws IOException {
        int n = args.length > 0 ? Integer.parseInt(args[0]) : 200;
        BufferedOutputStream out = new BufferedOutputStream(System.out, 65536);
        out.write(("P4\n" + n + " " + n + "\n").getBytes(StandardCharsets.US_ASCII));

        int rowBytes = (n + 7) / 8;
        byte[] row = new byte[rowBytes];
        double invN = 2.0 / n;

        for (int y = 0; y < n; y++) {
            double ci = y * invN - 1.0;
            int byteAcc = 0;
            int bitNum = 0;
            int idx = 0;

            for (int x = 0; x < n; x++) {
                double cr = x * invN - 1.5;
                double zr = 0.0, zi = 0.0, tr = 0.0, ti = 0.0;
                for (int iter = 0; iter < 50 && (tr + ti <= 4.0); iter++) {
                    zi = 2.0 * zr * zi + ci;
                    zr = tr - ti + cr;
                    tr = zr * zr;
                    ti = zi * zi;
                }
                byteAcc = (byteAcc << 1) | ((tr + ti <= 4.0) ? 1 : 0);
                if (++bitNum == 8) {
                    row[idx++] = (byte) byteAcc;
                    byteAcc = 0;
                    bitNum = 0;
                }
            }
            if (bitNum > 0) {
                row[idx++] = (byte) (byteAcc << (8 - bitNum));
            }
            out.write(row, 0, rowBytes);
        }
        out.flush();
    }
}
