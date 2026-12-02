from vector import Vector3
import numpy as np

def tonumpy(p: Vector3, w = 1):
    return np.array([p.x, p.y, p.z, w])

def tovec3(p: np.ndarray):
    if p[3] != 0:
        return Vector3(p[0]/p[3], p[1]/p[3], p[2]/p[3])
    else:
        return Vector3(p[0], p[1], p[2])

def scale(x, y, z):
    return np.diag([x, y, z, 1])

def rotz(theta):
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        [c, -s, 0, 0],
        [s, c, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

def rotx(theta):
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s, c, 0],
        [0, 0, 0, 1]
    ])

def roty(theta):
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1]
    ])

def translate(dx, dy, dz):
    return np.array([
        [1, 0, 0, dx],
        [0, 1, 0, dy],
        [0, 0, 1, dz],
        [0, 0, 0, 1]
    ])
