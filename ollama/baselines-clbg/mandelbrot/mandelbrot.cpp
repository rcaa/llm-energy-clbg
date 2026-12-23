/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Greg Buchholz.
 */

#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char *argv[]) {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 200);
    std::printf("P4\n%d %d\n", n, n);

    const int row_bytes = (n + 7) / 8;
    std::vector<unsigned char> row(row_bytes);
    const double dn = static_cast<double>(n);

    for (int y = 0; y < n; ++y) {
        const double ci = 2.0 * static_cast<double>(y) / dn - 1.0;
        unsigned char byte_acc = 0;
        int bit_num = 0;
        int idx = 0;

        for (int x = 0; x < n; ++x) {
            const double cr = 2.0 * static_cast<double>(x) / dn - 1.5;
            double zr = 0.0, zi = 0.0, tr = 0.0, ti = 0.0;
            for (int iter = 0; iter < 50 && (tr + ti <= 4.0); ++iter) {
                zi = 2.0 * zr * zi + ci;
                zr = tr - ti + cr;
                tr = zr * zr;
                ti = zi * zi;
            }
            byte_acc = static_cast<unsigned char>((byte_acc << 1) | ((tr + ti <= 4.0) ? 1 : 0));
            if (++bit_num == 8) {
                row[idx++] = byte_acc;
                byte_acc = 0;
                bit_num = 0;
            }
        }
        if (bit_num > 0) {
            row[idx++] = static_cast<unsigned char>(byte_acc << (8 - bit_num));
        }
        std::fwrite(row.data(), 1, row_bytes, stdout);
    }
    return 0;
}
