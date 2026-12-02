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

Tipos de geometria reconhecidos (por duck typing, sem importar geometry.py):
  - Sphere         -> tem `r` e `model` (matriz 4x4)
  - TriangularMesh -> tem `vertices`, `normals`, `vertices_idx`, `normals_idx`
                      (é quebrada em triângulos individuais dentro da árvore)
  - qualquer classe com `bounding_box()` que devolva algo com `.min`/`.max`
  - o resto (ex.: Plan) é tratado como ilimitado: fica fora da árvore e é
    testado em todo raio.
"""

import numpy as np

try:
    from ray import Hit
except ImportError:  # estrutura antiga (antes do refactor)
    from raycasting_transforms import Hit

INF = float("inf")

MAX_DEPTH = 8
MAX_OBJECTS = 4

# Folga nas caixas: triângulos planos (espessura 0) e a tolerância EPSILON
# do Möller-Trumbore exigem que a caixa não seja degenerada.
PAD = 1e-6


class BoundingBox:
    """Caixa alinhada aos eixos. `lo` e `hi` são tuplas (x, y, z)."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_points(points):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        zs = [p[2] for p in points]
        return BoundingBox(
            (min(xs) - PAD, min(ys) - PAD, min(zs) - PAD),
            (max(xs) + PAD, max(ys) + PAD, max(zs) + PAD),
        )

    def union(self, other):
        return BoundingBox(
            tuple(min(a, b) for a, b in zip(self.lo, other.lo)),
            tuple(max(a, b) for a, b in zip(self.hi, other.hi)),
        )

    def overlaps(self, other):
        return (
            self.lo[0] <= other.hi[0] and self.hi[0] >= other.lo[0]
            and self.lo[1] <= other.hi[1] and self.hi[1] >= other.lo[1]
            and self.lo[2] <= other.hi[2] and self.hi[2] >= other.lo[2]
        )

    def cube(self):
        """Menor cubo com o mesmo centro que contém a caixa."""
        center = tuple((a + b) / 2 for a, b in zip(self.lo, self.hi))
        half = max(b - a for a, b in zip(self.lo, self.hi)) / 2
        return BoundingBox(
            tuple(c - half for c in center),
            tuple(c + half for c in center),
        )

    def octants(self):
        """As 8 caixas filhas. Bit 0 = x, bit 1 = y, bit 2 = z (1 = metade alta)."""
        mid = tuple((a + b) / 2 for a, b in zip(self.lo, self.hi))
        boxes = []
        for i in range(8):
            lo = tuple(mid[k] if (i >> k) & 1 else self.lo[k] for k in range(3))
            hi = tuple(self.hi[k] if (i >> k) & 1 else mid[k] for k in range(3))
            boxes.append(BoundingBox(lo, hi))
        return boxes

    def intersect_ray(self, o, d, t0, t1):
        """Teste de slabs. Devolve (t_entrada, t_saida) em [t0, t1] ou None."""
        for k in range(3):
            if abs(d[k]) < 1e-12:
                # raio paralelo ao slab: só passa se a origem estiver dentro
                if o[k] < self.lo[k] or o[k] > self.hi[k]:
                    return None
            else:
                inv = 1.0 / d[k]
                ta = (self.lo[k] - o[k]) * inv
                tb = (self.hi[k] - o[k]) * inv
                if ta > tb:
                    ta, tb = tb, ta
                if ta > t0:
                    t0 = ta
                if tb < t1:
                    t1 = tb
                if t0 > t1:
                    return None
        return t0, t1


# ---------------------------------------------------------------------------
# Primitivas
# ---------------------------------------------------------------------------

class MeshTriangle:
    """Um triângulo de uma TriangularMesh, com a mesma interpolação de normal."""

    __slots__ = ("mesh", "a", "b", "c", "na", "nb", "nc")

    def __init__(self, mesh, v, n):
        self.mesh = mesh
        self.a, self.b, self.c = (mesh.vertices[i] for i in v)
        self.na, self.nb, self.nc = (mesh.normals[i] for i in n)

    def bounding_box(self):
        pts = [(p.x, p.y, p.z) for p in (self.a, self.b, self.c)]
        return BoundingBox.from_points(pts)

    def hit(self, ray):
        res = type(self.mesh)._moller_trumbore(ray, self.a, self.b, self.c)
        if res is None:
            return []

        u, v, t = res
        w = 1.0 - u - v
        normal = (u * self.nb + v * self.nc + w * self.na).normalized()
        return [Hit(t, ray.at(t), normal)]


def _mesh_triangles(mesh):
    """Quebra a malha em MeshTriangle.

    Aceita índices achatados ([v0, v1, v2, v0, v1, v2, ...], como o
    TriangularMesh.hit espera) ou lista de faces ([[v0, v1, v2], ...], como o
    loader do .obj devolve). Faces com mais de 3 vértices viram um leque.
    """
    vidx, nidx = mesh.vertices_idx, mesh.normals_idx

    if vidx and not isinstance(vidx[0], (list, tuple)):
        faces_v = [vidx[i:i + 3] for i in range(0, len(vidx) - 2, 3)]
        faces_n = [nidx[i:i + 3] for i in range(0, len(nidx) - 2, 3)]
    else:
        faces_v, faces_n = vidx, nidx

    tris = []
    for fv, fn in zip(faces_v, faces_n):
        for k in range(1, len(fv) - 1):
            tris.append(MeshTriangle(
                mesh,
                (fv[0], fv[k], fv[k + 1]),
                (fn[0], fn[k], fn[k + 1]),
            ))
    return tris


def _sphere_box(sphere):
    """Caixa da esfera: transforma o cubo [-r, r]^3 pela matriz model."""
    r = sphere.r
    pts = []
    for sx in (-r, r):
        for sy in (-r, r):
            for sz in (-r, r):
                p = sphere.model @ np.array([sx, sy, sz, 1.0])
                pts.append((float(p[0]), float(p[1]), float(p[2])))
    return BoundingBox.from_points(pts)


def _geometry_box(geometry):
    """Caixa da geometria, ou None se ela for ilimitada/desconhecida."""
    if hasattr(geometry, "bounding_box"):
        bb = geometry.bounding_box()
        if isinstance(bb, BoundingBox):
            return bb
        return BoundingBox.from_points([tuple(bb.min), tuple(bb.max)])

    if hasattr(geometry, "r") and hasattr(geometry, "model"):
        return _sphere_box(geometry)

    if hasattr(geometry, "vertices") and hasattr(geometry, "vertices_idx"):
        pts = [(v.x, v.y, v.z) for v in geometry.vertices]
        return BoundingBox.from_points(pts) if pts else None

    return None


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
    def __init__(self, objects, max_depth=MAX_DEPTH, max_objects=MAX_OBJECTS,
                 split_meshes=True):
        """
        objects      : SceneObjects (com .geometry) ou geometrias soltas
        max_depth    : profundidade máxima da árvore
        max_objects  : acima disso a folha é subdividida (se ainda houver
                       profundidade)
        split_meshes : se True, cada triângulo da malha vira um item; se
                       False, a malha inteira é um único item
        """
        self.max_depth = max_depth
        self.max_objects = max_objects
        self.unbounded = []
        self._query = 0

        items = []
        for obj in objects:
            geometry = getattr(obj, "geometry", obj)

            if split_meshes and hasattr(geometry, "vertices_idx"):
                for tri in _mesh_triangles(geometry):
                    items.append(_Item(obj, tri, tri.bounding_box()))
                continue

            box = _geometry_box(geometry)
            if box is None:
                self.unbounded.append(_Item(obj, geometry, None))
            else:
                items.append(_Item(obj, geometry, box))

        self.root = None
        if items:
            total = items[0].box
            for it in items[1:]:
                total = total.union(it.box)
            self.root = self._build(total.cube(), items, 0)

    # ---------- construção ----------

    def _build(self, box, items, depth):
        node = _Node(box)

        if len(items) <= self.max_objects or depth >= self.max_depth:
            node.items = items
            return node

        buckets = [
            [it for it in items if it.box.overlaps(cb)]
            for cb in box.octants()
        ]

        # Se todo filho não vazio recebe todos os itens, subdividir não
        # separa nada (itens grandes que cobrem a caixa toda): vira folha.
        if all(len(b) == len(items) for b in buckets if b):
            node.items = items
            return node

        node.children = [
            self._build(cb, b, depth + 1) if b else None
            for cb, b in zip(box.octants(), buckets)
        ]
        return node

    # ---------- consulta ----------

    def closest_hit(self, ray, t_min=1.0, t_max=INF):
        """Interseção mais próxima com t_min < t < t_max.

        t_min = 1.0 reproduz o filtro `hit.t > 1` do raycasting atual.
        Devolve (objeto, Hit), ou (None, None) se o raio não acertar nada.
        Não é thread-safe (usa um contador interno por consulta).
        """
        o = (ray.origin.x, ray.origin.y, ray.origin.z)
        d = (ray.direction.x, ray.direction.y, ray.direction.z)

        self._query += 1
        state = [t_max, None, None]  # melhor t, dono, hit

        for it in self.unbounded:
            self._test(it, ray, t_min, state)

        if self.root is not None:
            self._visit(self.root, ray, o, d, t_min, state)

        return state[1], state[2]

    def _test(self, item, ray, t_min, state):
        for hit in item.geometry.hit(ray):
            if t_min < hit.t < state[0]:
                state[0] = hit.t
                state[1] = item.owner
                state[2] = hit

    def _visit(self, node, ray, o, d, t_min, state):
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
            span = child.box.intersect_ray(o, d, t_min, state[0])
            if span is not None:
                candidates.append((span[0], child))

        candidates.sort(key=lambda c: c[0])
        for t_in, child in candidates:
            if t_in > state[0]:
                break
            self._visit(child, ray, o, d, t_min, state)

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
