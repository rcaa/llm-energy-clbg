import sys

def eval_A(i, j):
    return 1.0 / ((i + j) * (i + j + 1) // 2 + i + 1)

def mat_vec_mult(A, u):
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += A[i][j] * u[j]
    return v

def mat_vec_transpose_mult(A, u):
    v = [0.0] * N
    for i in range(N):
        for j in range(N):
            v[i] += A[j][i] * u[j]
    return v

N = int(sys.argv[1])
A = [[eval_A(i, j) for j in range(N)] for i in range(N)]
u = [1.0] * N

for _ in range(10):
    v = mat_vec_transpose_mult(A, mat_vec_mult(A, u))
    u = mat_vec_transpose_mult(A, mat_vec_mult(A, v))

vBv = sum(u[i] * v[i] for i in range(N))
vv = sum(v[i] * v[i] for i in range(N))
result = (vBv / vv) ** 0.5

print('%0.9f' % result)
