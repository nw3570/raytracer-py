from geometry import EPSILON

class BVHPrimitive:
    def __init__(self, primitive, bounds):
        self.primitive = primitive
        self.bounds = bounds
        self.centroid = primitive.centroid()

class BVHNode:
    def __init__(self, bounds):
        self.bounds = bounds

        self.first = None
        self.count = 0

        self.left = None
        self.right = None

    def make_leaf(self, first, count):
        self.first = first
        self.count = count

    def make_internal(self, left, right):
        self.bounds = left.bounds.union(right.bounds)
        self.left = left
        self.right = right
        self.count = 0

    def is_leaf(self):
        return self.left is None and self.right is None

class BVH:
    def __init__(self, objects, boxes, leaf_capacity=2):
        self.leaf_capacity = leaf_capacity
        self.primitives = [
            BVHPrimitive(objects[i], boxes[i])
            for i in range (0, len(objects))
        ]
        
        self.root = (
            self._build(0, len(self.primitives))
            if self.primitives else None
        )

    def closest_hit(self, ray, t_min=EPSILON, t_max=float("inf")):
        if self.root is None:
            return None
        
        root_interval = self.root.bounds.intersect_fast(ray, t_min, t_max)
        if root_interval is None:
            return None

        stack = [(self.root, root_interval[0])]
        hit_min = None

        while stack:
            node, t_near = stack.pop()

            if t_near > t_max:
                continue

            if node.is_leaf():
                for i in range(node.first, node.first + node.count):
                    hits = self.primitives[i].primitive.hit(ray)

                    for hit in hits:
                        if t_min < hit.t < t_max:
                            t_max = hit.t
                            hit_min = hit

                continue

            left_int = node.left.bounds.intersect_fast(ray, t_min, t_max)
            right_int = node.right.bounds.intersect_fast(ray, t_min, t_max)
            
            # O nó mais distante após o nó mais próximo.
            if left_int and right_int:
                if left_int[0] < right_int[0]:
                    stack.append((node.right, right_int[0]))
                    stack.append((node.left, left_int[0]))
                else:
                    stack.append((node.left, left_int[0]))
                    stack.append((node.right, right_int[0]))
            elif left_int:
                stack.append((node.left, left_int[0]))
            elif right_int:
                stack.append((node.right, right_int[0]))
        
        return hit_min

    def _median_split(self, bounds, first, end):
        ext = bounds.high - bounds.low
        axis = max(range(3), key=lambda i: ext[i])

        self.primitives[first:end] = sorted(
            self.primitives[first:end],
            key=lambda prim: prim.centroid[axis]
        )

        return (first + end) // 2

    def _build(self, first, end):
        bounds = self.primitives[first].bounds

        for i in range(first + 1, end):
            bounds = bounds.union(self.primitives[i].bounds)

        node = BVHNode(bounds)
        count = end - first

        if count <= self.leaf_capacity:
            node.make_leaf(first, count)
        else:
            mid = self._median_split(bounds, first, end)
            left  = self._build(first, mid)
            right = self._build(mid, end)

            node.make_internal(left, right)
        
        return node
