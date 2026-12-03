MAX_DEPTH = 10
MAX_TRI = 2

class Node:
    def __init__(self, axis=None, cut=None, left=None, right=None, scene=None):
        self.axis = axis    # eixo do corte
        self.cut = cut      # coordenada do corte no eixo
        self.left = left    # filho esquerdo
        self.right = right  # filho direito
        self.scene = scene  # para os nos folha

    def is_leaf(self):
        return not self.left and not self.right

class KDTree:
    def __init__(self, scene):
        box = scene.objects[0].world_bounds()
        for obj in scene.objects[1:]:
            box = box.union(obj.world_bounds())

        self.bmin = box.low
        self.bmax = box.high
        self.root = self.build_tree(scene.objects)

    def build_tree(self, scene, depth=0, k=3):
        # Caso base 1:
        if len(scene) <= MAX_TRI or depth >= MAX_DEPTH:
            return Node(scene=scene) # cria um no folha

        axis = depth % k # a divisao resulta em 0, 1 ou 2 (x, y, z)
        centroids = []
        for obj in scene:
            centroids.append(obj.centroid()[axis])       
        centroids.sort()
        mid = len(centroids) // 2
        cut = (centroids[mid - 1] + centroids[mid]) / 2

        # Divide a cena em dois
        left = []
        right = []
        for obj in scene:
            box = obj.world_bounds()
            if box.low[axis] <= cut:
                left.append(obj)
            if box.high[axis] >= cut:
                right.append(obj)

        # Caso base 2:
        if len(left) == len(scene) or len(right) == len(scene):
            return Node(scene=scene)

        # Caso recursivo
        return Node(
            axis=axis,
            cut=cut,
            left=self.build_tree(left, depth=depth+1),
            right=self.build_tree(right, depth=depth+1)
        )

    # Verifica se a caixa da cena é atingida
    def _hit_box(self, ray, bmin, bmax):
        t_in = 0.0
        t_out = float('inf')

        for axis in range(3):
            o = ray.origin[axis]
            d = ray.direction[axis]
            if d == 0: # se a direcao e zero, so a origem importa
                if o < bmin[axis] or o > bmax[axis]:
                    return False
            else:
                t1 = (bmin[axis] - o) / d
                t2 = (bmax[axis] - o) / d
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_in:
                    t_in = t1
                if t2 < t_out:
                    t_out = t2
                if t_in > t_out:
                    return False 
        return True

    def _search_tree(self, node, ray, objects, seen):
        if node.is_leaf():
            for obj in node.scene:
                if id(obj) not in seen:
                    seen.add(id(obj))
                    objects.append(obj)
            return

        o = ray.origin[node.axis]
        d = ray.direction[node.axis]
        if o < node.cut:
            near, far = node.left, node.right
            crossing_ray = d > 0
        else:
            near, far = node.right, node.left
            crossing_ray = d < 0

        self._search_tree(near, ray, objects, seen)
        # Verifica se o raio cruza pro outro lado
        if crossing_ray:
            self._search_tree(far, ray, objects, seen)

    def find_objects(self, ray):
        objects = []
        seen = set() # evita repetir objetos
        if self._hit_box(ray, self.bmin, self.bmax):
            self._search_tree(self.root, ray, objects, seen)  
        return objects
