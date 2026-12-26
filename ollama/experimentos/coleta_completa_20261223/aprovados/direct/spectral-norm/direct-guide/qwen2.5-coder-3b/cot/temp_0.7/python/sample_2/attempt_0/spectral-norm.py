import sys
import math

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def matrix_vector_mult(matrix, vector):
    N = len(vector)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[i] += matrix[i][j] * vector[j]
    return result

def matrix_transpose_vector_mult(matrix, vector):
    N = len(vector)
    result = [0.0] * N
    for i in range(N):
        for j in range(N):
            result[i] += matrix[j][i] * vector[j]
    return result

def spectral_norm(N):
    u = [1.0] * N
    for _ in range(10):
        v = matrix_transpose_vector_mult(matrix, matrix_vector_mult(matrix, u))
        u = matrix_transpose_vector_mult(matrix, matrix_vector_mult(matrix, v))

    vBv = sum(u[i] * v[i] for i in range(N))
    vv = sum(v[i] * v[i] for i in range(N))
    result = math.sqrt(vBv / vv)
    print(f"{result:.9f}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python spectral_norm.py <N>")
        sys.exit(1)

    N = int(sys.argv[1])
    matrix = [[eval_A(i, j) for j in range(N)] for i in range(N)]
    spectral_norm(N)
