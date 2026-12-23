/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Sebastien Loisel.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

inline double eval_A(int i, int j) {
    return 1.0 / ((i + j) * (i + j + 1) / 2 + i + 1);
}

void eval_A_times_u(const std::vector<double> &u, std::vector<double> &au) {
    const int n = static_cast<int>(u.size());
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += eval_A(i, j) * u[j];
        }
        au[i] = sum;
    }
}

void eval_At_times_u(const std::vector<double> &u, std::vector<double> &atu) {
    const int n = static_cast<int>(u.size());
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += eval_A(j, i) * u[j];
        }
        atu[i] = sum;
    }
}

void eval_AtA_times_u(
    const std::vector<double> &u,
    std::vector<double> &atau,
    std::vector<double> &tmp
) {
    eval_A_times_u(u, tmp);
    eval_At_times_u(tmp, atau);
}

}  // namespace

int main(int argc, char *argv[]) {
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 100);
    std::vector<double> u(n, 1.0), v(n, 0.0), tmp(n, 0.0);

    for (int i = 0; i < 10; ++i) {
        eval_AtA_times_u(u, v, tmp);
        eval_AtA_times_u(v, u, tmp);
    }

    double vBv = 0.0;
    double vv = 0.0;
    for (int i = 0; i < n; ++i) {
        vBv += u[i] * v[i];
        vv += v[i] * v[i];
    }

    std::printf("%.9f\n", std::sqrt(vBv / vv));
    return 0;
}
