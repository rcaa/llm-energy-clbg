/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Paul Hsieh & Joern Inge Vestgaarden.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int LINE_LEN = 60;
constexpr int IM = 139968;
constexpr int IA = 3877;
constexpr int IC = 29573;

int g_seed = 42;

inline double next_random(double max_val) {
    g_seed = (g_seed * IA + IC) % IM;
    return max_val * g_seed / static_cast<double>(IM);
}

struct AminoAcid {
    char c;
    double p;
};

const char ALU[] =
    "GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGA"
    "TCACCTGAGGTCAGGAGTTCGAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACT"
    "AAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTGTAATCCCAGCTACTCGGGAG"
    "GCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCG"
    "CCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA";

void make_cumulative(std::vector<AminoAcid> &table) {
    double cp = 0.0;
    for (auto &item : table) {
        cp += item.p;
        item.p = cp;
    }
}

void make_repeat_fasta(const char *header, const char *seq, int n) {
    std::fputs(header, stdout);
    const int seq_len = static_cast<int>(std::strlen(seq));
    std::vector<char> extended(seq_len + LINE_LEN);
    std::memcpy(extended.data(), seq, seq_len);
    std::memcpy(extended.data() + seq_len, seq, LINE_LEN);

    int pos = 0;
    char line[LINE_LEN + 1];
    while (n > 0) {
        int m = (n < LINE_LEN) ? n : LINE_LEN;
        std::memcpy(line, extended.data() + pos, m);
        line[m] = '\n';
        std::fwrite(line, 1, m + 1, stdout);
        pos = (pos + m) % seq_len;
        n -= m;
    }
}

void make_random_fasta(const char *header, const std::vector<AminoAcid> &table, int n) {
    std::fputs(header, stdout);
    char line[LINE_LEN + 1];
    const std::size_t last = table.size() - 1;
    while (n > 0) {
        int m = (n < LINE_LEN) ? n : LINE_LEN;
        for (int i = 0; i < m; ++i) {
            double r = next_random(1.0);
            std::size_t j = 0;
            while (j < last && table[j].p < r) {
                ++j;
            }
            line[i] = table[j].c;
        }
        line[m] = '\n';
        std::fwrite(line, 1, m + 1, stdout);
        n -= m;
    }
}

}  // namespace

int main(int argc, char *argv[]) {
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 1000);

    std::vector<AminoAcid> iub = {
        {'a', 0.27}, {'c', 0.12}, {'g', 0.12}, {'t', 0.27},
        {'B', 0.02}, {'D', 0.02}, {'H', 0.02}, {'K', 0.02},
        {'M', 0.02}, {'N', 0.02}, {'R', 0.02}, {'S', 0.02},
        {'V', 0.02}, {'W', 0.02}, {'Y', 0.02},
    };
    std::vector<AminoAcid> homosapiens = {
        {'a', 0.3029549426680},
        {'c', 0.1979883004921},
        {'g', 0.1975473066391},
        {'t', 0.3015094502008},
    };
    make_cumulative(iub);
    make_cumulative(homosapiens);

    make_repeat_fasta(">ONE Homo sapiens alu\n", ALU, n * 2);
    make_random_fasta(">TWO IUB ambiguity codes\n", iub, n * 3);
    make_random_fasta(">THREE Homo sapiens frequency\n", homosapiens, n * 5);
    return 0;
}
