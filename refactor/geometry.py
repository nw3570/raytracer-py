import numpy as np
import math
from vector import Vector3
from ray import Ray
from transforms import tonumpy, tovec3

EPSILON = 1e-8

class Hit:
    def __init__(self, t, point, normal, mat):
        self.t = t
        self.point = point
        self.normal = normal
        self.material = mat

class BoundingBox:
    def __init__(self, low, high):
        self.low = low
        self.high = high

    def intersect(self, ray, t_min=0.0, t_max=float('inf')):
        for k in range(3):
            if abs(ray.direction[k]) < EPSILON:
                if ray.origin[k] < self.low[k] or ray.origin[k] > self.high[k]:
                    return None

                continue
            
            t1 = (self.low[k] - ray.origin[k]) / ray.direction[k]
            t2 = (self.high[k] - ray.origin[k]) / ray.direction[k]

            if t1 > t2:
                t1, t2 = t2, t1

            t_min = max(t_min, t1)
            t_max = min(t_max, t2)

            if t_min > t_max:
                return None

        return t_min, t_max


    def union(self, other):
        low = Vector3(
            min(self.low.x, other.low.x),
            min(self.low.y, other.low.y),
            min(self.low.z, other.low.z)
        )
        high = Vector3(
            max(self.high.x, other.high.x),
            max(self.high.y, other.high.y),
            max(self.high.z, other.high.z)
        )

        return BoundingBox(low, high)

    def overlaps(self, other):
        return (
            self.low.x <= other.high.x and self.high.x >= other.low.x
            and self.low.y <= other.high.y and self.high.y >= other.low.y
            and self.low.z <= other.high.z and self.high.z >= other.low.z
        )

    def octants(self):
        mid = (self.low + self.high) * 0.5
        boxes = []

        for i in range(8):
            low = Vector3(
                mid.x if i & 1 else self.low.x,
                mid.y if i & 2 else self.low.y,
                mid.z if i & 4 else self.low.z
            )
            high = Vector3(
                self.high.x if i & 1 else mid.x,
                self.high.y if i & 2 else mid.y,
                self.high.z if i & 4 else mid.z
            )

            boxes.append(BoundingBox(low, high))

        return boxes

    def cube(self):
        center = (self.low + self.high) / 2

        size = self.high - self.low
        half = max(size.x, size.y, size.z) / 2
        half_vec = Vector3(half, half, half)

        return BoundingBox(
            center - half_vec,
            center + half_vec
        )

class Triangle:
    def __init__(self, mesh, face_vertices, face_normals):
        self.mesh = mesh
        self.face_vertices = face_vertices
        self.face_normals = face_normals

    def _mesh_vertices(self):
        v0 = self.mesh.vertices[self.face_vertices[0]]
        v1 = self.mesh.vertices[self.face_vertices[1]]
        v2 = self.mesh.vertices[self.face_vertices[2]]

        return v0, v1, v2

    def _mesh_normals(self):
        n0 = self.mesh.normals[self.face_normals[0]]
        n1 = self.mesh.normals[self.face_normals[1]]
        n2 = self.mesh.normals[self.face_normals[2]]

        return n0, n1, n2

    def _moller_trumbore(self, ray):
        v0, v1, v2 = self._mesh_vertices()

        edge1 = v1 - v0
        edge2 = v2 - v0

        p = ray.direction.cross(edge2)
        det = p.dot(edge1)

        if abs(det) < EPSILON:
            return None

        inv_det = 1.0 / det
        s = ray.origin - v0
        u = inv_det * p.dot(s)

        if u < -EPSILON or u > 1.0 + EPSILON:
            return None

        q = s.cross(edge1)
        v = inv_det * q.dot(ray.direction)

        if v < -EPSILON or v + u >  1.0 + EPSILON:
            return None

        t = inv_det * edge2.dot(q)
        return u, v, t

    def world_bounds(self):
        pass

    def centroid(self):
        v0, v1, v2 = self._mesh_vertices()
        return (v0 + v1 + v2) / 3.0

    def hit(self, ray):
        res = self._moller_trumbore(ray)
        
        if res is None:
            return []
        
        u, v, t = res
        w = 1.0 - u - v

        n0, n1, n2 = self._mesh_normals()
        normal = (u * n1 + v * n2 + w * n0).normalized()

        return [Hit(t, ray.at(t), normal, self.mesh.material)]

class TriangularMesh:
    def __init__(self, name, vertices, normals, mat):
        self.name = name
        self.vertices = vertices
        self.normals = normals
        self.material = mat

class Sphere:
    def __init__(self, name, pos, r, mat):
        self.r = r
        self.name = name
        self.material = mat
 
        self.model = np.eye(4)
        self.model[0, 3] = pos.x
        self.model[1, 3] = pos.y
        self.model[2, 3] = pos.z

    def pos(self):
        return Vector3(self.model[0, 3], self.model[1, 3], self.model[2, 3])

    def world_bounds(self):
        pass

    def centroid(self):
        return self.pos()

    def hit(self, ray):
        invmodel = np.linalg.inv(self.model)

        O = ray.origin
        O = invmodel @ tonumpy(O)
        O = tovec3(O)
        
        D = invmodel @ tonumpy(ray.direction, 0)
        D = tovec3(D)
        
        C = Vector3(0, 0, 0)
        a = D.dot(D)
        b = (D*2).dot(O - C)
        c = (O-C).dot(O - C) - self.r**2
        delta = (b**2) - 4 * a * c
    
        normal_matrix = invmodel.T
        def to_world(t):
            p_local = O + t * D
            n_local = (p_local - C).normalized()
            p_world = tovec3(self.model @ tonumpy(p_local))
            n_world = tovec3(normal_matrix @ tonumpy(n_local, 0)).normalized()
            return Hit(t, p_world, n_world, self.material)
        eps = 1.0e-9
        if delta < -eps:
            return []
        elif abs(delta) < eps:
            t = -b/(2*a)
            p = O + t * D
            n = (p - C).normalized()
            return [to_world(t)]
        else:
            t1 = (-b + math.sqrt(delta))/(2*a)
            t2 = (-b - math.sqrt(delta))/(2*a)
            p1 = O + t1 * D
            n1 = (p1 - C).normalized()
            p2 = O + t2 * D
            n2 = (p2 - C).normalized()
    
            return [to_world(t1), to_world(t2)]

class Plan:
    def __init__(self, name, point, normal, mat):
        self.normal = normal
        self.point = point
        self.material = mat
        self.name = name

    def hit(self, ray):
        d = ray.direction.dot(self.normal)
        if abs(d) > 0.0001: 
            t = (self.point - ray.origin).dot(self.normal)/d
            p = ray.origin + t * ray.direction
            #print(" ray  = " , ray.origin)
            return [Hit(t, p, self.normal, material)]
        else:
            return []
