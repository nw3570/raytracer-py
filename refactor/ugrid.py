"""Estrutura de aceleração Uniform Grid (Grade Uniforme) para Raytracing.

Caixas, interseção raio-caixa, triângulos e esferas vêm de geometry.py:
cada objeto informa a própria caixa por `world_bounds()` (None = ilimitado,
ex.: Plan) e malhas entram como Triangle (um por face).
"""

import math
from vector import Vector3
from geometry import BoundingBox, EPSILON


def _clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def extract_primitives(scene):
    """Separa os objetos da cena em primitivas delimitadas (com AABB) e infinitas (ex.: Plan)."""
    bounded = []
    unbounded = []

    for obj in scene:
        bbox = obj.world_bounds()
        if bbox is None:
            unbounded.append(obj)
        else:
            bounded.append((obj, bbox))

    return bounded, unbounded


def compute_scene_bbox(bounded_primitives, padding=1e-4):
    """Calcula a BoundingBox global que envolve todas as primitivas delimitadas."""
    if not bounded_primitives:
        return BoundingBox(Vector3(-1.0, -1.0, -1.0), Vector3(1.0, 1.0, 1.0))

    total = BoundingBox.union_all(bbox for _, bbox in bounded_primitives)
    return total.expanded(padding)


def compute_grid_resolution(bbox, num_primitives, multiplier=4.0, max_resolution=128):
    """Calcula a resolução (nx, ny, nz) do grid usando a heurística cúbica padrão."""
    if num_primitives <= 0:
        return (1, 1, 1)

    wx = max(bbox.high.x - bbox.low.x, EPSILON)
    wy = max(bbox.high.y - bbox.low.y, EPSILON)
    wz = max(bbox.high.z - bbox.low.z, EPSILON)

    volume = wx * wy * wz
    density = (multiplier * num_primitives / volume) ** (1.0 / 3.0)

    nx = _clamp(int(round(wx * density)), 1, max_resolution)
    ny = _clamp(int(round(wy * density)), 1, max_resolution)
    nz = _clamp(int(round(wz * density)), 1, max_resolution)

    return (nx, ny, nz)


class UniformGrid:
    """Estrutura de aceleração espacial Uniform Grid com travessia 3D DDA (Amanatides & Woo)."""

    def __init__(
        self,
        scene=None,
        multiplier=4.0,
        max_resolution=128,
        resolution=None,
        default_t_min=EPSILON,
    ):
        self.multiplier = multiplier
        self.max_resolution = max_resolution
        self.default_t_min = default_t_min
        self.material = None

        self.bbox = BoundingBox(Vector3.zero(), Vector3.zero())
        self.resolution = (1, 1, 1)
        self.cell_size = Vector3(1.0, 1.0, 1.0)
        self.cells = [[]]
        self.unbounded_objects = []
        self.num_primitives = 0

        if scene is not None:
            self.build(scene, resolution=resolution)

    def _cell_index(self, ix, iy, iz):
        nx, ny, _ = self.resolution
        return ix + nx * (iy + ny * iz)

    def _point_to_voxel(self, point):
        nx, ny, nz = self.resolution
        ix = _clamp(int(math.floor((point.x - self.bbox.low.x) / self.cell_size.x)), 0, nx - 1)
        iy = _clamp(int(math.floor((point.y - self.bbox.low.y) / self.cell_size.y)), 0, ny - 1)
        iz = _clamp(int(math.floor((point.z - self.bbox.low.z) / self.cell_size.z)), 0, nz - 1)
        return ix, iy, iz

    def build(self, scene, resolution=None):
        """Constrói o grid uniforme a partir de uma lista de objetos da cena."""
        bounded, unbounded = extract_primitives(scene)
        self.unbounded_objects = unbounded
        self.num_primitives = len(bounded)

        self.bbox = compute_scene_bbox(bounded)

        if resolution is not None:
            self.resolution = (
                max(1, int(resolution[0])),
                max(1, int(resolution[1])),
                max(1, int(resolution[2])),
            )
        else:
            self.resolution = compute_grid_resolution(
                self.bbox,
                self.num_primitives,
                multiplier=self.multiplier,
                max_resolution=self.max_resolution,
            )

        nx, ny, nz = self.resolution
        extent_x = max(self.bbox.high.x - self.bbox.low.x, EPSILON)
        extent_y = max(self.bbox.high.y - self.bbox.low.y, EPSILON)
        extent_z = max(self.bbox.high.z - self.bbox.low.z, EPSILON)

        self.cell_size = Vector3(extent_x / nx, extent_y / ny, extent_z / nz)
        self.cells = [[] for _ in range(nx * ny * nz)]

        for prim_id, (prim, prim_bbox) in enumerate(bounded):
            self._insert_primitive(prim_id, prim, prim_bbox)

    def _insert_primitive(self, prim_id, prim, prim_bbox):
        min_ix, min_iy, min_iz = self._point_to_voxel(prim_bbox.low)
        max_ix, max_iy, max_iz = self._point_to_voxel(prim_bbox.high)

        nx, ny, _ = self.resolution
        entry = (prim_id, prim)

        for iz in range(min_iz, max_iz + 1):
            z_offset = ny * iz
            for iy in range(min_iy, max_iy + 1):
                yz_offset = nx * (iy + z_offset)
                for ix in range(min_ix, max_ix + 1):
                    self.cells[ix + yz_offset].append(entry)

    def intersect(self, ray, t_min=None, t_max=float("inf")):
        if t_min is None:
            t_min = self.default_t_min

        closest_t = t_max
        closest_hit = None
        closest_obj = None

        # 1. Testa objetos infinitos (ex.: planos)
        for obj in self.unbounded_objects:
            for h in obj.hit(ray):
                if t_min < h.t < closest_t:
                    closest_t = h.t
                    closest_hit = h
                    closest_obj = obj

        # 2. Se não há primitivas delimitadas, retorna o resultado dos objetos infinitos
        if self.num_primitives == 0:
            return closest_hit, closest_obj

        # 3. Testa interseção do raio com a BoundingBox global do grid
        box_hit = self.bbox.intersect_fast(ray, t_min, closest_t)
        if box_hit is None:
            return closest_hit, closest_obj

        t_enter, _ = box_hit
        t_start = max(t_enter, t_min)
        p_start = ray.at(t_start)

        nx, ny, nz = self.resolution
        ix, iy, iz = self._point_to_voxel(p_start)

        # Configuração dos passos 3D DDA (Amanatides & Woo)
        if ray.direction.x > 0.0:
            step_x = 1
            stop_x = nx
            t_delta_x = self.cell_size.x / ray.direction.x
            next_x = self.bbox.low.x + (ix + 1) * self.cell_size.x
            t_max_x = t_start + (next_x - p_start.x) / ray.direction.x
        elif ray.direction.x < 0.0:
            step_x = -1
            stop_x = -1
            t_delta_x = -self.cell_size.x / ray.direction.x
            next_x = self.bbox.low.x + ix * self.cell_size.x
            t_max_x = t_start + (next_x - p_start.x) / ray.direction.x
        else:
            step_x = 0
            stop_x = -1
            t_delta_x = float("inf")
            t_max_x = float("inf")

        if ray.direction.y > 0.0:
            step_y = 1
            stop_y = ny
            t_delta_y = self.cell_size.y / ray.direction.y
            next_y = self.bbox.low.y + (iy + 1) * self.cell_size.y
            t_max_y = t_start + (next_y - p_start.y) / ray.direction.y
        elif ray.direction.y < 0.0:
            step_y = -1
            stop_y = -1
            t_delta_y = -self.cell_size.y / ray.direction.y
            next_y = self.bbox.low.y + iy * self.cell_size.y
            t_max_y = t_start + (next_y - p_start.y) / ray.direction.y
        else:
            step_y = 0
            stop_y = -1
            t_delta_y = float("inf")
            t_max_y = float("inf")

        if ray.direction.z > 0.0:
            step_z = 1
            stop_z = nz
            t_delta_z = self.cell_size.z / ray.direction.z
            next_z = self.bbox.low.z + (iz + 1) * self.cell_size.z
            t_max_z = t_start + (next_z - p_start.z) / ray.direction.z
        elif ray.direction.z < 0.0:
            step_z = -1
            stop_z = -1
            t_delta_z = -self.cell_size.z / ray.direction.z
            next_z = self.bbox.low.z + iz * self.cell_size.z
            t_max_z = t_start + (next_z - p_start.z) / ray.direction.z
        else:
            step_z = 0
            stop_z = -1
            t_delta_z = float("inf")
            t_max_z = float("inf")

        visited = set()

        # 4. Travessia voxel a voxel
        while True:
            cell = self.cells[ix + nx * (iy + ny * iz)]
            for prim_id, prim in cell:
                if prim_id in visited:
                    continue
                visited.add(prim_id)

                for h in prim.hit(ray):
                    if t_min < h.t < closest_t:
                        closest_t = h.t
                        closest_hit = h
                        closest_obj = getattr(prim, "mesh", prim)

            # Avança para o próximo voxel pela face de saída mais próxima.
            # Só interrompe quando closest_t <= t_saída_voxel, garantindo que
            # primitivas grandes não causem falsos positivos antes de voxels vizinhos.
            if t_max_x < t_max_y:
                if t_max_x < t_max_z:
                    if closest_t <= t_max_x:
                        break
                    ix += step_x
                    if ix == stop_x:
                        break
                    t_max_x += t_delta_x
                else:
                    if closest_t <= t_max_z:
                        break
                    iz += step_z
                    if iz == stop_z:
                        break
                    t_max_z += t_delta_z
            else:
                if t_max_y < t_max_z:
                    if closest_t <= t_max_y:
                        break
                    iy += step_y
                    if iy == stop_y:
                        break
                    t_max_y += t_delta_y
                else:
                    if closest_t <= t_max_z:
                        break
                    iz += step_z
                    if iz == stop_z:
                        break
                    t_max_z += t_delta_z

        return closest_hit, closest_obj

    def closest_hit(self, ray, t_min=None, t_max=float("inf")):
        closest_hit, closest_obj = self.intersect(ray, t_min=t_min, t_max=t_max)
        if closest_hit is None:
            return None

        mat = getattr(closest_obj, "material", None)
        self.material = mat
        closest_hit.material = mat
        closest_hit.obj = closest_obj
        return closest_hit


def create_uniform_grid(
    scene,
    multiplier=4.0,
    max_resolution=128,
    resolution=None,
    t_min=EPSILON,
):
    """Função fábrica para criar e construir um UniformGrid a partir de uma cena."""
    return UniformGrid(
        scene=scene,
        multiplier=multiplier,
        max_resolution=max_resolution,
        resolution=resolution,
        default_t_min=t_min,
    )
