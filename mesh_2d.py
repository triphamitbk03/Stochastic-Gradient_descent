"""
mesh_2d.py

2D orthographic mesh viewer for top-down surface visualization.
This module provides a Mesh2D class that renders a 2D projection of the 3D surface
using orthographic projection, useful for contour and top-view displays.

Based on implementation from Gradient-Descent-Visualizer/objects.py
"""

from libs.buffer import *
from libs import transform as T
from libs.shader import *
import ctypes
import glfw
import math
import numpy as np
from math import sqrt


def newmesh_2d(points):
    """
    Generate 2D mesh vertices, indices, and colors for orthographic top-view rendering.
    
    Parameters
    ----------
    points : np.ndarray
        Array of 3D points (x, y, z) representing the surface.
        
    Returns
    -------
    vertices : np.ndarray
        Vertex positions (N, 3) as float32.
    indices : np.ndarray
        Triangle indices for rendering as uint32.
    colors : np.ndarray
        Per-vertex colors (N, 3) as float32.
    """
    vertices = np.array(points, dtype=np.float32)
    num_points = len(points)
    numEdge = int(sqrt(num_points)) - 1
    indices = []
    
    # ---- Extract and normalize z (height) values ----
    geopotential_heights = np.asarray([point[2] for point in points])
    min_height, max_height = geopotential_heights.min(), geopotential_heights.max()
    normalized_heights = (geopotential_heights - min_height) / (max_height - min_height)
    normalized_heights = normalized_heights.astype(float) ** 0.4  # power scaling

    # ---- Apply sigmoid transformation for contrast enhancement ----
    def sigmoid(x, steepness=13.5):
        return 1 / (1 + np.exp(-steepness * (x - 0.5)))
    
    sigmoid_heights = sigmoid(normalized_heights)

    # ---- Manual 3-color interpolation (same as 3D mesh for consistency) ----
    cp_min = np.array((0.0, 0.0, 0.4), dtype=np.float32)   # dark blue (Min)
    cp_mid = np.array((0.0, 0.65, 0.0), dtype=np.float32)  # medium green (Mid)
    cp_max = np.array((0.9, 0.3, 0.0), dtype=np.float32)   # orange/red (Max)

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

    # ---- Generate indices for triangle strip mesh ----
    for j in range(numEdge):
        for i in range(numEdge):
            point = (numEdge + 1) * j + i
            # Two triangles per grid cell (counter-clockwise winding)
            indices += [
                point, point + 1, point + numEdge + 1,
                point + 1, point + numEdge + 2, point + numEdge + 1
            ]

    colors = colors.astype(np.float32)
    indices = np.array(indices, dtype=np.uint32)

    return vertices, indices, colors


class Mesh2D(object):
    """
    2D mesh object for orthographic top-view rendering.
    
    This class sets up an orthographic projection based on the mesh bounds and
    renders a flat 2D view of the surface, useful for contour maps and top-down
    visualization.
    
    Attributes
    ----------
    vertices : np.ndarray
        Mesh vertex positions.
    indices : np.ndarray
        Triangle indices for rendering.
    colors : np.ndarray
        Per-vertex RGB colors.
    x_min, x_max, y_min, y_max, z_min, z_max : float
        Bounding box of the mesh (used for orthographic projection).
    vao : VAO
        Vertex Array Object managing GPU buffers.
    shader : Shader
        Compiled GLSL shader program.
    uma : UManager
        Uniform manager for uploading matrices to shaders.
    """
    
    def __init__(self, points, vert_shader, frag_shader):
        """
        Initialize Mesh2D with surface points and shader files.
        
        Parameters
        ----------
        points : np.ndarray or list
            Array of 3D points (x, y, z) representing the surface.
        vert_shader : str
            Path to vertex shader file.
        frag_shader : str
            Path to fragment shader file.
        """
        points = np.asarray(points)
        self.vertices, self.indices, self.colors = newmesh_2d(points)
        
        # Compute bounding box for orthographic projection
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        self.x_min, self.x_max = x.min(), x.max()
        self.y_min, self.y_max = y.min(), y.max()
        self.z_min, self.z_max = z.min(), z.max()
        
        print(f"[Mesh2D] Bounds: x[{self.x_min:.2f}, {self.x_max:.2f}], y[{self.y_min:.2f}, {self.y_max:.2f}], z[{self.z_min:.2f}, {self.z_max:.2f}]")
        print(f"[Mesh2D] Vertices: {len(self.vertices)}, Indices: {len(self.indices)}, Colors: {len(self.colors)}")

        self.vao = VAO()
        self.shader = Shader(vert_shader, frag_shader)
        self.uma = UManager(self.shader)
        
    def setup(self):
        """
        Set up VAO (vertex attributes) and upload initial uniforms to GPU.
        
        Returns
        -------
        self : Mesh2D
            Returns self for method chaining.
        """
        # Add vertex position (location 0) and color (location 2) attributes
        self.vao.add_vbo(0, self.vertices, ncomponents=3, dtype=GL.GL_FLOAT, 
                        normalized=False, stride=0, offset=None)
        self.vao.add_vbo(2, self.colors, ncomponents=3, dtype=GL.GL_FLOAT, 
                        normalized=False, stride=0, offset=None)
        self.vao.add_ebo(self.indices)

        # Set up orthographic projection based on mesh bounds
        # Use larger z-range to ensure all geometry is visible
        z_range = max(abs(self.z_min), abs(self.z_max)) * 2 + 10
        projection = T.ortho(self.x_min, self.x_max, self.y_min, self.y_max, -z_range, z_range)
        model = np.identity(4, dtype=np.float32)
        view = np.identity(4, dtype=np.float32)
        
        GL.glUseProgram(self.shader.render_idx)
        self.uma.upload_uniform_matrix4fv(projection, 'projection', True)
        self.uma.upload_uniform_matrix4fv(view, 'view', True)
        self.uma.upload_uniform_matrix4fv(model, 'model', True)
        
        return self

    def draw(self, model=None):
        """
        Draw the 2D mesh using the current shader and VAO.
        
        Parameters
        ----------
        model : np.ndarray, optional
            4x4 model transformation matrix. If provided, will be applied to
            the modelview matrix before rendering. Default is None (identity).
        """
        GL.glUseProgram(self.shader.render_idx)
        
        # Optionally apply model transformation (useful for animated objects)
        if model is not None:
            self.uma.upload_uniform_matrix4fv(model, 'model', True)

        self.vao.activate()
        # Draw as triangles (not triangle strip like 3D mesh)
        GL.glDrawElements(GL.GL_TRIANGLES, self.indices.shape[0], GL.GL_UNSIGNED_INT, None)

    def key_handler(self, key):
        """
        Handle keyboard input (placeholder for future extensions).
        
        Parameters
        ----------
        key : int
            GLFW key code.
        """
        if key == glfw.KEY_1:
            self.selected_texture = 1
        if key == glfw.KEY_2:
            self.selected_texture = 2
