from libs.buffer import *
from libs import transform as T
from libs.shader import *
from libs.normals import *
import ctypes
import glfw
import math
import numpy as np
from sympy import *

from math import sqrt


def newmesh(points):# convert 3D coordinates of 3d surfface to mesh vertices, indices and color
    vertices, indices = points, []
    numEdge = int(sqrt(len(points))) - 1

    # ---- Lấy giá trị Z (độ cao) và chuẩn hóa ----
    z_values = np.asarray([v[2] for v in vertices])
    minZ, maxZ = float(z_values.min()), float(z_values.max())
    normalized_z = (z_values - minZ) / (maxZ - minZ) if maxZ > minZ else np.zeros_like(z_values)
    normalized_z = normalized_z ** 0.4  # làm mềm chênh lệch màu

    # ---- Hàm sigmoid để tăng tương phản giữa vùng cao và thấp ----
    def sigmoid(x, steepness=13.5):
        return 1 / (1 + np.exp(-steepness * (x - 0.5)))

    sigmoid_heights = sigmoid(normalized_z)

    # ---- Manual 3-color interpolation (Min: dark blue -> Mid: white -> Max: orange/red) ----
    # This avoids requiring matplotlib at runtime and directly computes RGB per-value.
    cp_min = np.array((0.0, 0.0, 0.4), dtype=np.float32)   # dark blue (Min)
    # Use green in the mid-range so the center of the surface is easier to read
    cp_mid = np.array((0.0, 0.65, 0.0), dtype=np.float32)  # medium green (Mid)
    cp_max = np.array((0.9, 0.3, 0.0), dtype=np.float32)    # orange / dark red (Max)

    t = np.asarray(sigmoid_heights, dtype=np.float32)
    colors = np.empty((t.shape[0], 3), dtype=np.float32)

    # Interpolate: for t in [0,0.5] -> cp_min -> cp_mid; for t in (0.5,1] -> cp_mid -> cp_max
    lower = t <= 0.5
    upper = ~lower

    if np.any(lower):
        f = (t[lower] / 0.5)[:, None]
        colors[lower] = (1.0 - f) * cp_min + f * cp_mid

    if np.any(upper):
        f = ((t[upper] - 0.5) / 0.5)[:, None]
        colors[upper] = (1.0 - f) * cp_mid + f * cp_max

    color = colors.astype(np.float32)

    # ---- Sinh indices ----
    for j in range(numEdge):
        for i in range(numEdge):
            point = (numEdge + 1) * j + i
            indices += [point, point, point + numEdge + 1, point + 1, point + numEdge + 2]
            if i == numEdge - 1:
                for k in range(numEdge):
                    indices += [(numEdge + 1) * j + (numEdge - k - 1), (numEdge + 1) * j + (numEdge - k - 1)]

    vertices = np.array(vertices, dtype=np.float32)
    indices = np.array(indices, dtype=np.uint32)

    return vertices, indices, color


class Mesh(object):
    def __init__(self, points, vert_shader, frag_shader):
        self.vertices, self.indices, self.colors = newmesh(points)
        self.normals = generate_normals(self.vertices, self.indices)    

        self.vao = VAO()
        self.shader = Shader(vert_shader, frag_shader)
        self.uma = UManager(self.shader)
        
    def setup(self):
        self.vao.add_vbo(0, self.vertices, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(1, self.normals, ncomponents=3, stride=0, offset=None)
        self.vao.add_vbo(2, self.colors, ncomponents=3, stride=0, offset=None)
        
        self.vao.add_ebo(self.indices)

        model = np.identity(4, dtype=np.float32)
        view = T.lookat(
            eye=np.array([0.0, 0.0, 5.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            up=np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        projection = T.perspective(45.0, 1.0, 0.1, 100.0)
        normalMat = np.transpose(np.linalg.inv(model[:3, :3]))
        

        # Light
        I_light = np.array([
            [0.5, 0.5, 0.5],  # diffuse
            [1.0, 1.0, 1.0],  # specular
            [0.5, 0.5, 0.5]  # ambient
        ], dtype=np.float32).T
        light_pos = np.array([0, 0, -1000], dtype=np.float32)

        # Materials
        K_materials = np.array([
            [0.54,      0.89,       0.63],  # diffuse
            [0.316228,	0.316228,	0.316228],  # specular
            [0.135,	    0.2225,	    0.1575]  # ambient
        ], dtype=np.float32).T
        
        shininess = 200.0
        mode = 2

        GL.glUseProgram(self.shader.render_idx)
        self.uma.upload_uniform_matrix4fv(model, 'model', True)
        self.uma.upload_uniform_matrix4fv(view, 'view', True)
        self.uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.uma.upload_uniform_matrix3fv(normalMat, 'normalMat', True)

        self.uma.upload_uniform_matrix3fv(I_light, 'I_light', False)
        self.uma.upload_uniform_vector3fv(light_pos, 'light_pos')

        self.uma.upload_uniform_matrix3fv(K_materials, 'K_materials', False)
        self.uma.upload_uniform_scalar1f(shininess, 'shininess')
        self.uma.upload_uniform_scalar1i(mode, 'mode')
        
        return self

    def draw(self, projection, view, model):
        GL.glUseProgram(self.shader.render_idx)
        normalMat = np.transpose(np.linalg.inv(model[:3, :3]))

        self.uma.upload_uniform_matrix4fv(model, 'model', True)
        self.uma.upload_uniform_matrix4fv(view, 'view', True)
        self.uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.uma.upload_uniform_matrix3fv(normalMat, 'normalMat', True)

        self.vao.activate()
        GL.glDrawElements(GL.GL_TRIANGLE_STRIP, self.indices.shape[0], GL.GL_UNSIGNED_INT, None)

    def key_handler(self, key):

        if key == glfw.KEY_1:
            self.selected_texture = 1
        if key == glfw.KEY_2:
            self.selected_texture = 2