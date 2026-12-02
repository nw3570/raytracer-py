from vector import Vector3
from wavefront import loader
from render import Scene, Camera, Image, raycasting
from geometry import Sphere, Plan, Triangle, TriangularMesh
from shading import Material, Light
from bvh import BVH
import sys
import time

def save_img(path, img):
    with open(path, "w+") as f:
        f.write("P3\n")
        f.write(f"{img.W} {img.H}\n")
        f.write("255\n")
        for i in range(img.H):
            for j in range(img.W):
                pixel = img.get_pixel(i, j)
                f.write(f"{pixel[0]} {pixel[1]} {pixel[2]}")
                if j < img.W - 1:
                    f.write(" ")
            f.write("\n")

img = Image(400, 400)
camera = Camera(Vector3(0, 0, 2), 90.0)
cena = Scene(background=[50, 50, 50, 255])

neutral = Material(
    albedo=Vector3(0.7, 0.7, 0.7),
    ka=0.5, kd=0.7, ks=0.3, ns=32
)

ambiente = Material(
    albedo=Vector3(0.7, 0.7, 0.7),
    ka=1.0, kd=0.0, ks=0.0, ns=32
)
difusa = Material(
    albedo=Vector3(0.7, 0.7, 0.7),
    ka=0.0, kd=1.0, ks=0.0, ns=32
)
especular = Material(
    albedo=Vector3(0.7, 0.7, 0.7),
    ka=0.0, kd=0.0, ks=1.0, ns=32
)

if len(sys.argv) > 1:
    v, vn, fv, fvn = loader(sys.argv[1])

    malha = TriangularMesh("malha1", v, vn, neutral)
    nfaces = len(fv)

    for i in range(0, nfaces):
        cena.objects.append(Triangle(malha, fv[i], fvn[i]))
else:
    #cena.objects = [
    #    Sphere("f1", Vector3(-10.0, 0.0, 0.0), 1.0, neutral),
    #    Sphere("f2", Vector3(8.0, 5.0, -3.0), 0.8, neutral),
    #    Sphere("f3", Vector3(0.0, -12.0, 4.0), 1.5, neutral),
    #    Sphere("f4", Vector3(15.0, -8.0, 2.0), 0.7, neutral),
    #    Sphere("f5", Vector3(-6.0, 10.0, -5.0), 1.2, neutral),
    #    Sphere("f6", Vector3(3.0, 4.0, 14.0), 0.6, neutral),
    #]

    cena.objects = [
        Sphere("c1", Vector3(0.0, 0.0, 0.0), 1.0, neutral),
        Sphere("c2", Vector3(1.5, 0.2, 0.0), 0.8, neutral),
        Sphere("c3", Vector3(-1.2, 0.5, 0.3), 0.7, neutral),
        Sphere("c4", Vector3(0.3, 1.6, 0.2), 0.9, neutral),
        Sphere("c5", Vector3(-0.5, -1.4, 0.0), 0.6, neutral),
        Sphere("c6", Vector3(1.0, -1.2, 0.5), 0.5, neutral),
    ]

lampada = Light(position=Vector3(0, 1.0, 3.0), color=Vector3(1.0, 1.0, 1.0))
cena.lights.append(lampada)

def print_tree(node, depth=0):
    prefix = "  " * depth

    if node.is_leaf():
        print(f"{prefix}Leaf: first={node.first}, count={node.count}")
    else:
        print(f"{prefix}Internal")
        print_tree(node.left, depth + 1)
        print_tree(node.right, depth + 1)

bvh = BVH(cena.objects)
print_tree(bvh.root)
start = time.perf_counter()
raycasting(img, camera, cena, bvh)
end = time.perf_counter()

print(f"box tests: {bvh.b}, primitive tests: {bvh.n}")
print(f"Tempo: {end - start} segundos")
save_img("output.ppm", img)
