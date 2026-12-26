#include <iostream>
#include <cmath>
#include <vector>

double eval_A(int i, int j) {
    int k = (i + j) * (i + j + 1) / 2 + i + 1;
    return 1.0 / k;
}

void mat_vec_mul(const std::vector<double>& u, std::vector<double>& v, int N) {
    v.resize(N);
    for (int i = 0; i < N; ++i) {
        v[i] = 0.0;
        for (int j = 0; j < N; ++j) {
            v[i] += eval_A(i, j) * u[j];
        }
    }
}

void mat_vec_mul_transpose(const std::vector<double>& u, std::vector<double>& v, int N) {
    v.resize(N);
    for (int i = 0; i < N; ++i) {
        v[i] = 0.0;
        for (int j = 0; j < N; ++j) {
            v[i] += eval_A(j, i) * u[j];
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <N>" << std::endl;
        return 1;
    }

    int N = std::atoi(argv[1]);
    std::vector<double> u(N, 1.0);
    std::vector<double> v(N);
    std::vector<double> tmp(N);

    for (int iter = 0; iter < 10; ++iter) {
        mat_vec_mul_transpose(u, v, N);
        mat_vec_mul(v, tmp, N);
        v.swap(tmp);
        mat_vec_mul_transpose(v, u, N);
        mat_vec_mul(u, tmp, N);
        u.swap(tmp);
    }

    double vBv = 0.0, vv = 0.0;
    for (int i = 0; i < N; ++i) {
        vBv += u[i] * v[i];
        vv += v[i] * v[i];
    }

    double result = std::sqrt(vBv / vv);
    std::printf("%.9f\n", result);

    return 0;
}
