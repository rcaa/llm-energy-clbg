/* The Computer Language Benchmarks Game
 * https://salsa.debian.org/benchmarksgame-team/benchmarksgame/
 *
 * Baseline reference implementation adapted from Jon Harrop & Alex Mizrahi.
 */

#include <algorithm>
#include <cstdlib>
#include <iostream>

struct Node {
    Node *l;
    Node *r;

    Node() : l(nullptr), r(nullptr) {}
    Node(Node *l2, Node *r2) : l(l2), r(r2) {}
    ~Node() {
        delete l;
        delete r;
    }

    int check() const {
        if (l) {
            return l->check() + 1 + r->check();
        }
        return 1;
    }
};

static Node *make(int d) {
    if (d == 0) {
        return new Node();
    }
    return new Node(make(d - 1), make(d - 1));
}

int main(int argc, char *argv[]) {
    const int min_depth = 4;
    const int n = (argc >= 2 ? std::atoi(argv[1]) : 10);
    const int max_depth = std::max(min_depth + 2, n);
    const int stretch_depth = max_depth + 1;

    Node *stretch = make(stretch_depth);
    std::cout << "stretch tree of depth " << stretch_depth
              << "\t check: " << stretch->check() << "\n";
    delete stretch;

    Node *long_lived_tree = make(max_depth);
    for (int d = min_depth; d <= max_depth; d += 2) {
        int iterations = 1 << (max_depth - d + min_depth);
        int check = 0;
        for (int i = 1; i <= iterations; ++i) {
            Node *a = make(d);
            check += a->check();
            delete a;
        }
        std::cout << iterations << "\t trees of depth " << d
                  << "\t check: " << check << "\n";
    }

    std::cout << "long lived tree of depth " << max_depth
              << "\t check: " << long_lived_tree->check() << "\n";
    delete long_lived_tree;
    return 0;
}
