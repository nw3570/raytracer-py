from geometry import BoundingBox, EPSILON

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
    def __init__(self, objects, boxes):
        box = BoundingBox.union_all(boxes)
        self.bmin = box.low
        self.bmax = box.high
        self.root = self.build_tree(objects)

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

    # Verifica se a caixa da cena é atingida e devolve o intervalo do raio dentro dela
    def _hit_box(self, ray, bmin, bmax, t_min, t_max):
        t_in = t_min
        t_out = t_max

        for axis in range(3):
            o = ray.origin[axis]
            d = ray.direction[axis]
            if d == 0: # se a direcao e zero, so a origem importa
                if o < bmin[axis] or o > bmax[axis]:
                    return None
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
                    return None
        return t_in, t_out

    # t0, t1: trecho do raio que está dentro da célula deste nó
    def _search_tree(self, node, ray, t_min, best, t0, t1):
        if node.is_leaf():
            for obj in node.scene:
                for hit in obj.hit(ray):
                    if t_min < hit.t < best[1]:
                        best[0], best[1] = hit, hit.t
            return

        o = ray.origin[node.axis]
        d = ray.direction[node.axis]

        # Se a origem está exatamente no plano, desempata pela direção do raio
        if o < node.cut or (o == node.cut and d > 0):
            near, far = node.left, node.right
        else:
            near, far = node.right, node.left

        if d == 0: # paralelo ao plano: nunca cruza para o outro lado
            self._search_tree(near, ray, t_min, best, t0, t1)
            return

        t = (node.cut - o) / d # instante em que o raio cruza o plano

        if t < 0 or t > t1:
            # Não cruza o plano dentro da célula: só o lado perto
            self._search_tree(near, ray, t_min, best, t0, t1)
        elif t < t0:
            # Já entra na célula do outro lado do plano: só o lado longe
            self._search_tree(far, ray, t_min, best, t0, t1)
        else:
            # Cruza dentro da célula: perto primeiro, em [t0, t]
            self._search_tree(near, ray, t_min, best, t0, t)

            # Parada antecipada: se já achou um acerto antes do plano,
            # nada do lado longe pode ser mais próximo
            if t < best[1]:
                self._search_tree(far, ray, t_min, best, t, t1)

    def closest_hit(self, ray, t_min=EPSILON, t_max=float("inf")):
        best = [None, t_max]
        interval = self._hit_box(ray, self.bmin, self.bmax, t_min, t_max)
        if interval is not None:
            self._search_tree(self.root, ray, t_min, best, interval[0], interval[1])
        return best[0]
