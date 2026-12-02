from vector import Vector3

BIG = 1e30

class Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction
        self.invdir = Vector3(
            1.0 / self.direction.x if self.direction.x != 0.0 else BIG,
            1.0 / self.direction.y if self.direction.y != 0.0 else BIG,
            1.0 / self.direction.z if self.direction.z != 0.0 else BIG
        )

    def at(self, t):
        return self.origin + (self.direction * t)
