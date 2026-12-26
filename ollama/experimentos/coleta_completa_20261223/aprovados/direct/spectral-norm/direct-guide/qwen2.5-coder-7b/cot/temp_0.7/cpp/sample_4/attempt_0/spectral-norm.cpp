#include <iostream>
#include <cmath>
#include <vector>

// Function to calculate the value of A(i, j) using the given formula
double eval_A(int i, int j) {
    return 1.0 / (((i + j) * (i + j + 1)) / 2 + i + 1);
}

// Function to multiply matrix A with vector u
std::vector<double> mat_mult(const std::vector<double>& u, int N) {
    std::vector<double> v(N);
    for (int i = 0; i < N; ++i) {
        v[i] = 0.0;
        for (int j = 0; j < N; ++j) {
            v[i] += eval_A(i, j) * u[j];
        }
    }
    return v;
}

// Function to multiply matrix A^T with vector u
std::vector<double> mat_trans_mult(const std::vector<double>& u, int N) {
    std::vector<double> v(N);
    for (int i = 0; i < N; ++i) {
        v[i] = 0.0;
        for (int j = 0; j < N; ++j) {
            v[i] += eval_A(j, i) * u[j];
        }
    }
    return v;
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <N>" << std::endl;
        return 1;
    }

    int N = std::atoi(argv[1]);
    if (N <= 0) {
        std::cerr << "N must be a positive integer" << std::endl;
        return 1;
    }

    // Initialize vector u with all elements equal to 1.0
    std::vector<double> u(N, 1.0);
    std::vector<double> v(N);

    // Perform 10 iterations of v = A^T A * u followed by u = A^T A * v
    for (int k = 0; k < 10; ++k) {
        v = mat_trans_mult(mat_mult(u, N), N);
        u = mat_trans_mult(mat_mult(v, N), N);
    }

    // Calculate vBv and vv
    double vBv = 0.0;
    double vv = 0.0;
    for (int i = 0; i < N; ++i) {
        vBv += u[i] * v[i];
        vv += v[i] * v[i];
    }

    // Calculate and print the result
    double result = std::sqrt(vBv / vv);
    printf("%.9f\n", result);

    return 0;
}
