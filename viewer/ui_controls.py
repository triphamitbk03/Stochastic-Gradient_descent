import imgui
import numpy as np
from viewer.trajectories import recompute_trajectory

SIZE = 10
RES = 120

def render_ui(viewer):
    imgui.begin("Surface Controls", closable=False)
    _, viewer.wireframe = imgui.checkbox("Wireframe (W)", viewer.wireframe)
    _, viewer.spin = imgui.checkbox("Auto-rotate (R)", viewer.spin)

    if imgui.button("Reset camera"):
        viewer.trackball.reset()

    io = imgui.get_io()
    imgui.separator()
    imgui.text(f"FPS: {io.framerate:.1f}")
    imgui.text(f"Size: {SIZE}, Resolution: {RES}x{RES}")

    # --------------------------------------------------
    # 💡 Shading mode selection (radio buttons instead of dropdown)
    # --------------------------------------------------
    imgui.separator()
    imgui.text("Shading Mode")

    if imgui.radio_button("Gouraud", viewer.shading_mode == "Gouraud"):
        viewer.shading_mode = "Gouraud"
        viewer._last_mode = None  # force reload

    imgui.same_line()

    if imgui.radio_button("Phong", viewer.shading_mode == "Phong"):
        viewer.shading_mode = "Phong"
        viewer._last_mode = None  # force reload

    # Nếu shader compile lỗi, hiển thị
    if hasattr(viewer, 'shader_error') and viewer.shader_error:
        imgui.separator()
        imgui.text_colored("⚠️ Shader compile/link error:", 1.0, 0.5, 0.0)
        imgui.text_wrapped(viewer.shader_error)

    # --------------------------------------------------
    # Các controls khác
    # --------------------------------------------------
    changed, viewer.learning_rate = imgui.slider_float("Learning Rate", viewer.learning_rate, 0.001, 0.05, "%.4f")
    changed, viewer.max_steps = imgui.slider_int("Max Steps", int(viewer.max_steps), 1000, 100000)
    changed, viewer.init_x = imgui.slider_float("Initial X", viewer.init_x, -SIZE/2, SIZE/2, "%.3f")
    changed, viewer.init_y = imgui.slider_float("Initial Y", viewer.init_y, -SIZE/2, SIZE/2, "%.3f")

    if imgui.button("Random Start"):
        viewer.init_x = float(np.random.uniform(-SIZE/2, SIZE/2))
        viewer.init_y = float(np.random.uniform(-SIZE/2, SIZE/2))

    changed, viewer.speed_scale = imgui.slider_float("Speed", viewer.speed_scale, 0.1, 5.0, "%.2f")

    if imgui.button("Re-run Gradient Descent"):
        recompute_trajectory(viewer)

    imgui.end()
