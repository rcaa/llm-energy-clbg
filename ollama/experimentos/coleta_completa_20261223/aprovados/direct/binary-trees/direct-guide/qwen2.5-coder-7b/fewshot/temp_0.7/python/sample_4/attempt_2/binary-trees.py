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

def deallocate_tree(node):
    if node:
        deallocate_tree(node.left)
        deallocate_tree(node.right)
        del node

def check_tree(node):
    if not node:
        return 0
    return 1 + check_tree(node.left) + check_tree(node.right)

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
        i = 1
        check_sum = 0
        while i <= iterations:
            tree = allocate_tree(depth)
            check_sum += check_tree(tree)
            deallocate_tree(tree)
            i += 1
        print(f"{iterations}\t trees of depth {depth}\t check: {check_sum}")
    print(f"long lived tree of depth {max_depth}\t check: {check_tree(long_lived_tree)}")

if __name__ == '__main__':
    main(int(sys.argv[1]))
