"""Octree como estrutura de aceleração para o raytracer.

Uso básico (no lugar do laço "for obj in scene.objects" do raycasting):

    from octree import Octree

    tree = Octree(scene.objects)          # constrói uma vez por cena
    ...
    obj, hit = tree.closest_hit(ray)      # para cada raio
    if obj is not None:
        ...  # obj.material, hit.point, hit.normal, hit.t

A árvore aceita tanto SceneObject (qualquer objeto com `.geometry` e
`.material`) quanto geometrias soltas. O que é devolvido em `obj` é sempre
o item que foi passado na construção.

Cada geometria informa a própria caixa por `world_bounds()` (BoundingBox de
geometry.py). Se devolver None (ex.: Plan), o objeto fica fora da árvore e é
testado em todo raio. Malhas entram como Triangle (um por face), exatamente
como o raytracer.py já monta a cena.
"""

from geometry import BoundingBox

INF = float("inf")

MAX_DEPTH = 8
MAX_OBJECTS = 4

# Folga nas caixas: triângulos planos (espessura 0) e a tolerância EPSILON
# do Möller-Trumbore exigem que a caixa não seja degenerada.
PAD = 1e-6


class _Item:
    """Elemento guardado nas folhas: geometria + dono + caixa."""

    __slots__ = ("owner", "geometry", "box", "mark")

    def __init__(self, owner, geometry, box):
        self.owner = owner
        self.geometry = geometry
        self.box = box
        self.mark = -1  # "mailbox": último raio que já testou este item


class _Node:
    __slots__ = ("box", "children", "items")

    def __init__(self, box):
        self.box = box
        self.children = None  # lista de 8 (None onde não há itens) ou None
        self.items = None     # só nas folhas


# ---------------------------------------------------------------------------
# Octree
# ---------------------------------------------------------------------------

class Octree:
    def __init__(self, objects, max_depth=MAX_DEPTH, max_objects=MAX_OBJECTS):
        """
        objects      : SceneObjects (com .geometry) ou geometrias soltas
        max_depth    : profundidade máxima da árvore
        max_objects  : acima disso a folha é subdividida (se ainda houver
                       profundidade)
        """
        self.max_depth = max_depth
        self.max_objects = max_objects
        self.unbounded = []
        self._query = 0

        items = []
        for obj in objects:
            geometry = getattr(obj, "geometry", obj)

            box = geometry.world_bounds()
            if box is None:
                self.unbounded.append(_Item(obj, geometry, None))
            else:
                items.append(_Item(obj, geometry, box.expanded(PAD)))

        self.root = None
        if items:
            total = BoundingBox.union_all(it.box for it in items)
            self.root = self._build(total.cube(), items, 0)

    # ---------- construção ----------

    def _build(self, box, items, depth):
        node = _Node(box)

        if len(items) <= self.max_objects or depth >= self.max_depth:
            node.items = items
            return node

        octants = box.octants()
        buckets = [
            [it for it in items if it.box.overlaps(cb)]
            for cb in octants
        ]

        # Se todo filho não vazio recebe todos os itens, subdividir não
        # separa nada (itens grandes que cobrem a caixa toda): vira folha.
        if all(len(b) == len(items) for b in buckets if b):
            node.items = items
            return node

        node.children = [
            self._build(cb, b, depth + 1) if b else None
            for cb, b in zip(octants, buckets)
        ]
        return node

    # ---------- consulta ----------

    def closest_hit(self, ray, t_min=1.0, t_max=INF):
        """Interseção mais próxima com t_min < t < t_max.

        t_min = 1.0 reproduz o filtro `hit.t > 1` do raycasting atual.
        Devolve (objeto, Hit), ou (None, None) se o raio não acertar nada.
        Não é thread-safe (usa um contador interno por consulta).
        """
        self._query += 1
        state = [t_max, None, None]  # melhor t, dono, hit

        for it in self.unbounded:
            self._test(it, ray, t_min, state)

        if self.root is not None:
            self._visit(self.root, ray, t_min, state)

        return state[1], state[2]

    def _test(self, item, ray, t_min, state):
        for hit in item.geometry.hit(ray):
            if t_min < hit.t < state[0]:
                state[0] = hit.t
                state[1] = item.owner
                state[2] = hit

    def _visit(self, node, ray, t_min, state):
        if node.children is None:
            for it in node.items:
                if it.mark == self._query:
                    continue  # item que atravessa várias folhas: testa uma vez
                it.mark = self._query
                self._test(it, ray, t_min, state)
            return

        # Visita os filhos do mais perto para o mais longe; assim, depois de
        # um acerto, os filhos que começam além dele são descartados.
        candidates = []
        for child in node.children:
            if child is None:
                continue
            span = child.box.intersect_fast(ray, t_min, state[0])
            if span is not None:
                candidates.append((span[0], child))

        candidates.sort(key=lambda c: c[0])
        for t_in, child in candidates:
            if t_in > state[0]:
                break
            self._visit(child, ray, t_min, state)

    # ---------- diagnóstico ----------

    def stats(self):
        """Contagens úteis para ajustar max_depth / max_objects."""
        info = {"nodes": 0, "leaves": 0, "max_depth": 0,
                "item_refs": 0, "unbounded": len(self.unbounded)}

        def walk(node, depth):
            info["nodes"] += 1
            info["max_depth"] = max(info["max_depth"], depth)
            if node.children is None:
                info["leaves"] += 1
                info["item_refs"] += len(node.items)
            else:
                for ch in node.children:
                    if ch is not None:
                        walk(ch, depth + 1)

        if self.root is not None:
            walk(self.root, 0)
        return info
