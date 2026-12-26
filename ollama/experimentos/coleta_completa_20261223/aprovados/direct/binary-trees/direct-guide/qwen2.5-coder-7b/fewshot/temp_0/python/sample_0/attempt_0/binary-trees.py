import sys

class TreeNode:
    def __init__(self, left=None, right=None):
        self.left = left
        self.right = right

def allocate_tree(depth):
    if depth == 0:
        return TreeNode()
    else:
        return TreeNode(allocate_tree(depth - 1), allocate_tree(depth - 1))

def check_tree(tree):
    if tree.left is None and tree.right is None:
        return 1
    else:
        return 1 + check_tree(tree.left) + check_tree(tree.right)

def deallocate_tree(tree):
    if tree.left is not None:
        deallocate_tree(tree.left)
    if tree.right is not None:
        deallocate_tree(tree.right)

def main(N):
    min_depth = 4
    max_depth = max(min_depth + 2, N)
    stretch_depth = max_depth + 1

    stretch_tree = allocate_tree(stretch_depth)
    print(f"stretch tree of depth {stretch_depth}\t check: {check_tree(stretch_tree)}")
    deallocate_tree(stretch_tree)

    long_lived_tree = allocate_tree(max_depth)

    for depth in range(min_depth, max_depth + 1, 2):
        iterations = 1 << (max_depth - depth + min_depth)
        check_sum = 0
        for _ in range(iterations):
            tree = allocate_tree(depth)
            check_sum += check_tree(tree)
            deallocate_tree(tree)
        print(f"{iterations}\t trees of depth {depth}\t check: {check_sum}")

    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")
    deallocate_tree(long_lived_tree)

if __name__ == '__main__':
    main(int(sys.argv[1]))
