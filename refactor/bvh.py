from geometry import BoundingBox, Hit, EPSILON

class BVHPrimitive:
    def __init__(self, primitive):
        self.primitive = primitive
        self.bounds = primitive.world_bounds()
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
    def __init__(self, objects, leaf_max=2):
        self.leaf_max = leaf_max
        self.primitives = [BVHPrimitive(obj) for obj in objects]
        self.root = (
            self._build(0, len(self.primitives))
            if self.primitives else None
        )

        self.n = 0
        self.b = 0

    def closest_hit(self, ray):
        if self.root is None:
            return None
        
        root_interval = self.root.bounds.intersect_fast(ray)
        self.b += 1

        if root_interval is None:
            return None

        stack = [(self.root, root_interval)]
        hit_min = None

        while stack:
            node, interval = stack.pop()

            if hit_min is not None and interval[0] > hit_min.t:
                continue

            if node.is_leaf():
                for i in range(node.first, node.first + node.count):
                    self.n += 1
                    hits = self.primitives[i].primitive.hit(ray)

                    for hit in hits:
                        if hit.t > EPSILON and (hit_min is None or hit.t < hit_min.t):
                            hit_min = hit

                continue

            tmax = hit_min.t if hit_min is not None else float("inf")
            left_int = node.left.bounds.intersect_fast(ray, t_max=tmax)
            right_int = node.right.bounds.intersect_fast(ray, t_max=tmax)
            self.b += 2
            # O nó mais distante após o nó mais próximo.
            if left_int and right_int:
                if left_int[0] < right_int[0]:
                    stack.append((node.right, right_int))
                    stack.append((node.left, left_int))
                else:
                    stack.append((node.left, left_int))
                    stack.append((node.right, right_int))
            elif left_int:
                stack.append((node.left, left_int))
            elif right_int:
                stack.append((node.right, right_int))
        
        return hit_min

    def _median_split(self, bounds, first, end):
        ext = bounds.high - bounds.low
        axis = max(range(3), key=lambda i: ext[i])

        self.primitives[first:end] = sorted(
            self.primitives[first:end],
            key=lambda prim: prim.centroid[axis]
        )

        mid = (first + end) // 2
        return mid, axis

    def _build(self, first, end):
        bounds = self.primitives[first].bounds

        for i in range(first + 1, end):
            bounds = bounds.union(self.primitives[i].bounds)

        node = BVHNode(bounds)
        count = end - first

        if count <= self.leaf_max:
            node.make_leaf(first, count)
        else:
            mid, _ = self._median_split(bounds, first, end)
            left  = self._build(first, mid)
            right = self._build(mid, end)

            node.make_internal(left, right)
        
        return node
