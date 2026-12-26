import sys

def flip(perm, k):
    q = perm[:]
    flips = 0
    while q[0] != 0:
        k = q[0]
        q[:k+1] = q[:k+1][::-1]
        flips += 1
    return flips

def fannkuch_redux(N):
    perm1 = list(range(N))
    count = [0] * N
    r = N
    permCount = 0
    maxFlips = 0
    checksum = 0

    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1

        flips = flip(perm1, perm1[0])
        if flips > maxFlips:
            maxFlips = flips

        if permCount % 2 == 0:
            checksum += flips
        else:
            checksum -= flips

        while r != N:
            perm1[0:r+1] = perm1[1:r+1] + [perm1[0]]
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        else:
            break

        permCount += 1

    return checksum, maxFlips

if __name__ == "__main__":
    N = int(sys.argv[1])
    checksum, maxFlips = fannkuch_redux(N)
    print(checksum)
    print(f"Pfannkuchen({N}) = {maxFlips}")
