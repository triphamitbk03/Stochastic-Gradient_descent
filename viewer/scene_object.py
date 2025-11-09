import os
import numpy as np
from mesh import Mesh
from contour import Contour
from sphere import Sphere
from libs.transform import identity

def init_scene_objects(evaluated_points):
    surface = Mesh(evaluated_points, 'resources/shaders/gouraud.vert', 'resources/shaders/gouraud.frag').setup()
    contour = Contour(evaluated_points, 'resources/shaders/contour.vert', 'resources/shaders/contour.frag').setup()
    return surface, contour

def init_spheres():
    """Initialize textured spheres with optional Earth texture."""
    tex_vert = '/Users/phamnguyenviettri/Ses251/ComputerGraphic/tostudents/assignment1_1/shape3d/shaders/texture.vert'
    tex_frag = '/Users/phamnguyenviettri/Ses251/ComputerGraphic/tostudents/assignment1_1/shape3d/shaders/texture.frag'
    sphere0 = Sphere(0.3, tex_vert, tex_frag).setup()
    sphere1 = Sphere(0.3, tex_vert, tex_frag).setup()

    sphere0_rot = identity()
    sphere1_rot = identity()

    # Try to load Earth texture (absolute or relative path)
    earth_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', 'resources', 'textures', 'earth.jpg'
    ))

    if os.path.exists(earth_path):
        try:
            sphere0.uma.setup_texture('tex', earth_path)
            sphere1.uma.setup_texture('tex', earth_path)
            print(f"[Sphere] Loaded Earth texture: {earth_path}")
        except Exception as e:
            print(f"[Sphere] Failed to load texture: {e}")
    else:
        print(f"[Sphere] Texture not found at: {earth_path}")

    return sphere0, sphere1, sphere0_rot, sphere1_rot

def reload_surface_shader(evaluated_points, mode="Gouraud", viewer=None):
    """Reload surface shader when switching shading mode."""

    if mode == "Phong":
        vert = 'resources/shaders/phong_mesh.vert'
        frag = 'resources/shaders/phong_mesh.frag'
    elif mode == "Gouraud":
        vert = 'resources/shaders/gouraud.vert'
        frag = 'resources/shaders/gouraud.frag'
    else:
        raise ValueError(f"Unknown shading mode: {mode}")

    print(f"[Shader Reload] Using {mode} shading ({vert}, {frag})")

    try:
        mesh = Mesh(evaluated_points, vert, frag).setup()
        if viewer is not None:
            viewer.shader_error = None
        return mesh
    except Exception as e:
        err = str(e)
        print(f"[Shader Reload] ERROR loading shader ({vert}, {frag}): {err}")
        if viewer is not None:
            viewer.shader_error = err
        raise
