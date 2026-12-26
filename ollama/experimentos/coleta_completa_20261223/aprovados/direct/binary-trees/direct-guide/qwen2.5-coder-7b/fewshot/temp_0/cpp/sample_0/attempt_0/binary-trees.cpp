#include <iostream>
#include <cstdlib>
#include <cmath>

struct TreeNode {
    TreeNode* left;
    TreeNode* right;
    TreeNode() : left(nullptr), right(nullptr) {}
};

TreeNode* createNode() {
    return new TreeNode();
}

void deleteTree(TreeNode* node) {
    if (node) {
        deleteTree(node->left);
        deleteTree(node->right);
        delete node;
    }
}

TreeNode* createPerfectTree(int depth) {
    if (depth == 0) {
        return createNode();
    }
    TreeNode* node = createNode();
    node->left = createPerfectTree(depth - 1);
    node->right = createPerfectTree(depth - 1);
    return node;
}

int countNodes(TreeNode* node) {
    if (!node) return 0;
    return 1 + countNodes(node->left) + countNodes(node->right);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <N>" << std::endl;
        return 1;
    }

    int N = std::atoi(argv[1]);
    int min_depth = 4;
    int max_depth = std::max(min_depth + 2, N);
    int stretch_depth = max_depth + 1;

    TreeNode* stretch_tree = createPerfectTree(stretch_depth);
    std::cout << "stretch tree of depth " << stretch_depth << "\t check: " << countNodes(stretch_tree) << std::endl;
    deleteTree(stretch_tree);

    TreeNode* long_lived_tree = createPerfectTree(max_depth);

    for (int depth = min_depth; depth <= max_depth; depth += 2) {
        int iterations = 1 << (max_depth - depth + min_depth);
        int check = 0;

        for (int i = 0; i < iterations; ++i) {
            TreeNode* bottom_up_tree = createPerfectTree(depth);
            check += countNodes(bottom_up_tree);
            deleteTree(bottom_up_tree);
        }

        std::cout << iterations << "\t trees of depth " << depth << "\t check: " << check << std::endl;
    }

    std::cout << "long lived tree of depth " << max_depth << "\t check: " << countNodes(long_lived_tree) << std::endl;
    deleteTree(long_lived_tree);

    return 0;
}
