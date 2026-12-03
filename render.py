from shading import phong
from vector import Vector3
from ray import Ray
from geometry import EPSILON
from bvh import BVH
from ugrid import UniformGrid
from kd_tree import KDTree
from octree import Octree
import math

BOX_PADDING = 1e-6

class Image:
    def __init__(self, W, H, background=None):
        if background is None:
            background = [255, 255, 255, 255]
        self.W = W
        self.H = H
        self.background = background
        self.data = [0] * (self.W * self.H * 4)
        for i in range(H):
            for j in range(W):
                self.data[i * (4*W) + j * 4] = background[0]
                self.data[i * (4*W) + j * 4+1] = background[1]
                self.data[i * (4*W) + j * 4+2] = background[2]
                self.data[i * (4*W) + j * 4+3] = background[3]
    
    def set_pixel(self, i, j, cor):
        self.data[i * (4*self.W) + j * 4] = cor[0]
        self.data[i * (4*self.W) + j * 4+1] = cor[1]
        self.data[i * (4*self.W) + j * 4+2] = cor[2]
        self.data[i * (4*self.W) + j * 4+3] = cor[3]
    
    def get_pixel(self, i , j):
        cor = [0, 0, 0, 0]
        cor[0] = self.data[i * (4*self.W) + j * 4]
        cor[1] = self.data[i * (4*self.W) + j * 4+1]
        cor[2] = self.data[i * (4*self.W) + j * 4+2]
        cor[3] = self.data[i * (4*self.W) + j * 4+3]
        return cor

class Camera:
    def __init__(self, pos, fov):
        self.pos = pos
        self.fov = fov

class Scene:
    def __init__(self, background=None, env_light_color=None):
        if background is None:
            self.background = [255, 255, 255, 255]
        else:
            self.background = background
        
        if env_light_color is None:
            self.env_light_color = Vector3(1.0, 1.0, 1.0)
        else:
            self.env_light_color = env_light_color

        self.lights = []

        self._unbounded_obj = []
        self._bounded_obj = []
        self._bounded_boxes = []

        self.accel = None

    def add_object(self, obj):
        box = obj.world_bounds()

        if box is None:
            self._unbounded_obj.append(obj)
            return

        self._bounded_obj.append(obj)
        self._bounded_boxes.append(box.expanded(BOX_PADDING))

    def setup_ugrid(self):
        if not self._bounded_obj:
            return

        self.accel = UniformGrid(
            list(self._bounded_obj),
            list(self._bounded_boxes)
        )

    def setup_octree(self):
        if not self._bounded_obj:
            return

        self.accel = Octree(
            list(self._bounded_obj),
            list(self._bounded_boxes)
        )

    def setup_kd(self):
        if not self._bounded_obj:
            return

        self.accel = KDTree(
            list(self._bounded_obj),
            list(self._bounded_boxes)
        )

    def setup_bvh(self):
        if not self._bounded_obj:
            return

        self.accel = BVH(
            list(self._bounded_obj),
            list(self._bounded_boxes)
        )

    def closest_hit(self, ray):
        hit_min = None
        t_max = float("inf")

        for obj in self._unbounded_obj:
            hits = obj.hit(ray)

            for hit in hits:
                if hit.t > EPSILON and hit.t < t_max:
                    hit_min = hit
                    t_max = hit.t

        if self.accel is not None:
            hit = self.accel.closest_hit(ray, t_max=t_max)
            
            if hit is not None:
                hit_min = hit
        else:
            for obj in self._bounded_obj:
                hits = obj.hit(ray)

                for hit in hits:
                    if hit.t > EPSILON and hit.t < t_max:
                        hit_min = hit
                        t_max = hit.t
        
        return hit_min

def raycasting(img, camera, scene):
    h = math.tan( (camera.fov/2) * math.pi/180.0 )
    w = (img.W/img.H) * h

    for i in range(img.H):
        for j in range(img.W):
            xndc = 2 * (j + 0.5)/img.W - 1
            yndc = 1 - 2 * (i + 0.5)/img.H
            p = camera.pos + Vector3(xndc * w, yndc * h, -1)
            raydir = (p - camera.pos).normalized()
            #print("x, y = ", xndc, " : ", yndc) 
            ray = Ray(camera.pos,  raydir)
            
            hit_min = scene.closest_hit(ray)

            if hit_min is not None:
                color_vec = phong(
                    scene.lights, scene.env_light_color,
                    hit_min.point, hit_min.normal, camera.pos,
                    hit_min.material
                )
                color_vec.clamp(0, 1.0)

                corf = [
                    int(color_vec.x * 255), # R
                    int(color_vec.y * 255), # G
                    int(color_vec.z * 255), # B
                    255
                ]

                img.set_pixel(i, j, corf)
            else:
                img.set_pixel(i, j, scene.background)
    return img
