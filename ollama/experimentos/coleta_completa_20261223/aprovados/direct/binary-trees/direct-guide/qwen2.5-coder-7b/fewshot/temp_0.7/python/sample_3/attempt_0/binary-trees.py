import sys

class TreeNode:
    def __init__(self, left=None, right=None):
        self.left = left
        self.right = right

def bottom_up_tree(depth):
    if depth <= 0:
        return TreeNode()
    else:
        return TreeNode(left=bottom_up_tree(depth - 1), right=bottom_up_tree(depth - 1))

def check_tree(node):
    if node.left is None and node.right is None:
        return 1
    else:
        return 1 + check_tree(node.left) + check_tree(node.right)

def main():
    N = int(sys.argv[1])
    min_depth = 4
    max_depth = max(min_depth + 2, N)
    stretch_depth = max_depth + 1

    print(f"stretch tree of depth {stretch_depth}\t check: {check_tree(bottom_up_tree(stretch_depth))}")

    long_lived_tree = bottom_up_tree(max_depth)

    for depth in range(min_depth, max_depth + 1, 2):
        iterations = 1 << (max_depth - depth + min_depth)
        check_sum = 0
        for i in range(iterations):
            check_sum += check_tree(bottom_up_tree(depth))
        print(f"{iterations}\t trees of depth {depth}\t check: {check_sum}")

    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")

if __name__ == '__main__':
    main()
