#include <iostream>
#include <vector>
#include <algorithm>
#include <cstdlib>

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <N>" << std::endl;
        return 1;
    }

    int N = std::atoi(argv[1]);
    if (N < 1) {
        std::cerr << "N must be >= 1" << std::endl;
        return 1;
    }

    std::vector<int> perm1(N);
    std::vector<int> count(N);
    for (int i = 0; i < N; ++i) {
        perm1[i] = i;
        count[i] = 0;
    }
    int r = N;
    int permCount = 0;
    int maxFlips = 0;
    int checksum = 0;

    while (true) {
        while (r != 1) {
            count[r - 1] = r;
            r = r - 1;
        }

        int flips = 0;
        if (perm1[0] != 0) {
            std::vector<int> perm(perm1);
            while (perm[0] != 0) {
                int k = perm[0];
                std::reverse(perm.begin(), perm.begin() + k + 1);
                flips++;
            }
        }

        maxFlips = std::max(maxFlips, flips);
        if (permCount % 2 == 0) {
            checksum += flips;
        } else {
            checksum -= flips;
        }

        bool finished = false;
        while (true) {
            if (r == N) {
                finished = true;
                break;
            }

            std::rotate(perm1.begin(), perm1.begin() + 1, perm1.begin() + r + 1);
            count[r] = count[r] - 1;
            if (count[r] > 0) {
                break;
            }
            r = r + 1;
        }

        if (finished) {
            break;
        }

        permCount++;
    }

    std::cout << checksum << std::endl;
    std::cout << "Pfannkuchen(" << N << ") = " << maxFlips << std::endl;

    return 0;
}
