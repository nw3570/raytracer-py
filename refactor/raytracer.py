from vector import Vector3
from wavefront import loader
from render import Scene, Camera, Image, raycasting
from geometry import Sphere, Plan, Triangle, TriangularMesh
from shading import Material, Light
import sys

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

lampada = Light(position=Vector3(0, 1.0, 3.0), color=Vector3(1.0, 1.0, 1.0))
cena.lights.append(lampada)

raycasting(img, camera, cena)
save_img("output.ppm", img)
