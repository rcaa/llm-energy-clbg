import sys

class TreeNode:
    def __init__(self, left=None, right=None):
        self.left = left
        self.right = right

def create_tree(depth):
    if depth == 0:
        return TreeNode()
    else:
        return TreeNode(create_tree(depth - 1), create_tree(depth - 1))

def check_tree(node):
    if not node.left and not node.right:
        return 1
    return 1 + check_tree(node.left) + check_tree(node.right)

def main(N):
    min_depth = 4
    max_depth = max(min_depth + 2, N)
    stretch_depth = max_depth + 1

    # Allocate stretch tree
    stretch_tree = create_tree(stretch_depth)
    print(f"stretch tree of depth {stretch_depth}\t check: {check_tree(stretch_tree)}")

    # Allocate long-lived tree
    long_lived_tree = create_tree(max_depth)

    # Allocate and deallocate many bottom-up trees
    for depth in range(min_depth, max_depth + 1, 2):
        iterations = 1 << (max_depth - depth + min_depth)
        check_sum = 0
        for _ in range(iterations):
            tree = create_tree(depth)
            check_sum += check_tree(tree)
            del tree
        print(f"{iterations}\t trees of depth {depth}\t check: {check_sum}")

    # Check that the long-lived tree still exists
    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python program.py N")
        sys.exit(1)
    N = int(sys.argv[1])
    main(N)
