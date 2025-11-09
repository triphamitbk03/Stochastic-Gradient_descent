import os
import glfw
import OpenGL.GL as GL
import numpy as np
import imgui
from imgui.integrations.glfw import GlfwRenderer
import torch

from libs.transform import identity, quaternion_from_euler, quaternion_mul
from viewer.scene_object import init_scene_objects, reload_surface_shader, init_spheres
from viewer.trajectories import *  
from viewer.animation import *  
from viewer.input_handler import handle_mouse, on_key
from viewer.ui_controls import render_ui
from models.model import get_point


SIZE = 10
RES = 120


class Viewer:
    def __init__(self, width=1400, height=900):
        # ===============================================================
        # WINDOW INITIALIZATION
        # ===============================================================
        if not glfw.init():
            raise RuntimeError("Failed to init GLFW")

        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, True)
        glfw.window_hint(glfw.DEPTH_BITS, 24)

        # Main 3D window
        self.win = glfw.create_window(width, height, "Surface Viewer (Contour Only)", None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("Failed to create window")
        glfw.make_context_current(self.win)

        # Secondary top-down window
        self.top_win = glfw.create_window(int(width * 0.5), height, "Top/Contour View", None, self.win)
        if not self.top_win:
            glfw.destroy_window(self.win)
            glfw.terminate()
            raise RuntimeError("Failed to create top window")

        try:
            glfw.set_window_pos(self.top_win, 0, 40)
            glfw.set_window_pos(self.win, int(width * 0.5), 40)
        except Exception:
            pass

        # ===============================================================
        # UI + CAMERA SETUP
        # ===============================================================
        imgui.create_context()
        self.imgui = GlfwRenderer(self.win)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glClearColor(0.08, 0.08, 0.1, 1.0)

        from libs.transform import Trackball
        self.trackball = Trackball()
        self._mouse_prev = None
        glfw.set_key_callback(self.win, lambda *a: on_key(self, *a))

        self.wireframe = False
        self.spin = False
        self.shading_mode = "Gouraud"
        self.frame = 0

        # Dummy params (để tránh lỗi khi không dùng gradient descent)
        self.learning_rate = 0.008
        self.max_steps = 20000
        self.init_x = 0.0
        self.init_y = 0.0
        self.speed_scale = 1.0
        self._last_mode = self.shading_mode


        # ===============================================================
        # SURFACE & CONTOUR SETUP
        # ===============================================================
        os.makedirs("cache", exist_ok=True)
        cache_path = "cache/points.npy"
        if os.path.exists(cache_path):
            evaluated_points = np.load(cache_path)
        else:
            evaluated_points = get_point(SIZE, RES)
            np.save(cache_path, evaluated_points)

        self.surface, self.contour = init_scene_objects(evaluated_points)
        self.evaluated_points = evaluated_points

        # ===============================================================
        # (❌ COMMENTED OUT) Trajectories + Sphere Setup
        # ===============================================================
        (self.traj0, self.traj1), (self.traj_drawable_0, self.traj_drawable_1) = init_trajectories(
             SIZE, 0.008, 20000, 1e-5
         )
        self.traj_len0 = len(self.traj0)
        self.traj_len1 = len(self.traj1)
        self.sphere0, self.sphere1, self.sphere0_rot, self.sphere1_rot = init_spheres()

    # ===============================================================
    # RENDER LOOP (Surface + Contour only)
    # ===============================================================
    def run(self):
        while not (glfw.window_should_close(self.win) or glfw.window_should_close(self.top_win)):
            glfw.poll_events()
            glfw.make_context_current(self.win)

            self.imgui.process_inputs()
            imgui.new_frame()
            render_ui(self)
            # 🔄 Reload shader khi thay đổi mode shading
            if getattr(self, "_last_mode", None) != self.shading_mode:
                print(f"Reload shading: {self.shading_mode}")
                # Pass self so reload_surface_shader can attach any compile/link
                # error message to `self.shader_error` for display in the UI.
                self.surface = reload_surface_shader(self.evaluated_points, self.shading_mode, self)
                self._last_mode = str(self.shading_mode)

            handle_mouse(self)

            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            win_size = glfw.get_window_size(self.win)
            projection = self.trackball.projection_matrix(win_size)
            view = self.trackball.view_matrix()

            if self.spin:
                self.trackball.rotation = quaternion_mul(
                    self.trackball.rotation,
                    quaternion_from_euler(0.5, 0.0, 0.0)
                )


            # Draw 3D surface only
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE if self.wireframe else GL.GL_FILL)
            self.surface.draw(projection, view, identity())

            # (❌ COMMENTED OUT)
            self.traj_drawable_0.draw(projection, view, identity())
            self.traj_drawable_1.draw(projection, view, identity())
            draw_animated_sphere(self, projection, view, 0, simple=False)
            draw_animated_sphere(self, projection, view, 1, simple=False)

            imgui.render()
            self.imgui.render(imgui.get_draw_data())
            glfw.swap_buffers(self.win)

            # -----------------------------------------------
            # Top-Down Contour View
            # -----------------------------------------------
            glfw.make_context_current(self.top_win)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            top_size = glfw.get_window_size(self.top_win)

            top_view = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, -30],
                [0, 0, 0, 1]
            ], dtype=np.float32)
            top_projection = self.trackball.projection_matrix(top_size)

            # Draw contour only
            self.contour.draw(top_projection, top_view, identity())

            # (❌ COMMENTED OUT)
            self.traj_drawable_0.draw(top_projection, top_view, identity())
            self.traj_drawable_1.draw(top_projection, top_view, identity())
            draw_animated_sphere(self, top_projection, top_view, 0, simple=False)
            draw_animated_sphere(self, top_projection, top_view, 1, simple=False)

            self.frame += 1
            glfw.swap_buffers(self.top_win)

        # Cleanup
        self.imgui.shutdown()
        glfw.destroy_window(self.top_win)
        glfw.destroy_window(self.win)
        glfw.terminate()
