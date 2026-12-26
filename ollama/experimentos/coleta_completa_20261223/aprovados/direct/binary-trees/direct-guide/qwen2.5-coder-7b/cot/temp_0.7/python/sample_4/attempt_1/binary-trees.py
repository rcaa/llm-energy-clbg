import sys

class TreeNode:
    def __init__(self):
        self.left = None
        self.right = None

def allocate_tree(depth):
    if depth == 0:
        return TreeNode()
    node = TreeNode()
    node.left = allocate_tree(depth - 1)
    node.right = allocate_tree(depth - 1)
    return node

def check_tree(node):
    if node.left is None and node.right is None:
        return 1
    return 1 + check_tree(node.left) + check_tree(node.right)

def deallocate_tree(node):
    if node.left is not None:
        deallocate_tree(node.left)
    if node.right is not None:
        deallocate_tree(node.right)
    del node

def main():
    N = int(sys.argv[1])
    min_depth = 4
    max_depth = max(min_depth + 2, N)
    stretch_depth = max_depth + 1

    stretch_tree = allocate_tree(stretch_depth)
    print(f"stretch tree of depth {stretch_depth}\t check: {check_tree(stretch_tree)}")
    deallocate_tree(stretch_tree)

    long_lived_tree = allocate_tree(max_depth)

    for depth in range(min_depth, max_depth + 1, 2):
        iterations = 1 << (max_depth - depth + min_depth)
        check_sum = sum(check_tree(allocate_tree(depth)) for _ in range(iterations))
        for _ in range(iterations):
            deallocate_tree(allocate_tree(depth))
        print(f"{iterations}\t trees of depth {depth}\t check: {check_sum}")

    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")

if __name__ == "__main__":
    main()
