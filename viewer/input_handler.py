import glfw
import imgui

def handle_mouse(viewer):
    io = imgui.get_io()
    if io.want_capture_mouse:
        viewer._mouse_prev = None
        return

    x, y = glfw.get_cursor_pos(viewer.win)
    w, h = glfw.get_window_size(viewer.win)
    curr = (x, h - y)
    if glfw.get_mouse_button(viewer.win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
        if viewer._mouse_prev is not None:
            viewer.trackball.drag(viewer._mouse_prev, curr, (w, h))
    elif glfw.get_mouse_button(viewer.win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
        if viewer._mouse_prev is not None:
            viewer.trackball.pan(viewer._mouse_prev, curr)

    wheel = io.mouse_wheel
    if abs(wheel) > 1e-6:
        viewer.trackball.zoom(wheel, h)
    viewer._mouse_prev = curr

def on_key(viewer, _win, key, _scancode, action, _mods):
    if action in (glfw.PRESS, glfw.REPEAT):
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(viewer.win, True)
        elif key == glfw.KEY_W:
            viewer.wireframe = not viewer.wireframe
        elif key == glfw.KEY_R:
            viewer.spin = not viewer.spin
