import numpy as np
from libs.transform import translate, rotate
from math import radians

def draw_animated_sphere(viewer, projection, view, sphere_id, simple=False):
    """
    Vẽ quả cầu (sphere) di chuyển theo quỹ đạo tối ưu hóa gradient descent.
    - Nếu simple=False: sphere sẽ lăn thực tế (có xoay vật lý).
    - Nếu simple=True: sphere chỉ di chuyển (dùng cho top view 2D).

    Parameters
    ----------
    viewer : object
        Đối tượng Viewer chứa toàn bộ dữ liệu surface, trajectories, spheres, ...
    projection : np.ndarray
        Ma trận chiếu (Projection Matrix).
    view : np.ndarray
        Ma trận nhìn từ camera (View Matrix).
    sphere_id : int
        0 hoặc 1 — chọn sphere nào để vẽ.
    simple : bool
        True → chỉ di chuyển, False → vừa di chuyển vừa xoay (mặc định False).
    """

    # ----------------------------------------------------------------------
    # 1️⃣ Chọn dữ liệu tương ứng cho sphere 0 hoặc 1
    # ----------------------------------------------------------------------
    if sphere_id == 0:
        traj, traj_len = viewer.traj0, viewer.traj_len0
        sphere, rot_mat = viewer.sphere0, viewer.sphere0_rot
    else:
        traj, traj_len = viewer.traj1, viewer.traj_len1
        sphere, rot_mat = viewer.sphere1, viewer.sphere1_rot

    # Nếu không có dữ liệu quỹ đạo thì bỏ qua
    if traj_len == 0:
        return

    # ----------------------------------------------------------------------
    # 2️⃣ Xác định vị trí hiện tại và trước đó trên quỹ đạo
    # ----------------------------------------------------------------------
    # Dựa theo frame hiện tại và tốc độ (speed_scale)
    idx = int((viewer.frame * max(viewer.speed_scale, 0.01)) % traj_len)
    prev_idx = (idx - 1) % traj_len

    # Lấy vị trí hiện tại và trước đó trên quỹ đạo
    p_cur = traj[idx]
    p_prev = traj[prev_idx]

    # Tính vị trí quả cầu trong không gian (nâng cao thêm bán kính để nằm trên bề mặt)
    pos = np.array([
        p_cur[0],
        p_cur[1],
        p_cur[2] + sphere.radius  # tránh sphere "chìm" xuống surface
    ], dtype=np.float32)

    # ----------------------------------------------------------------------
    # 3️⃣ Nếu không phải simple mode → tính toán xoay (rolling rotation)
    # ----------------------------------------------------------------------
    if not simple:
        # Vector tiếp tuyến giữa 2 frame liên tiếp (hướng di chuyển)
        tangent = np.array([
            p_cur[0] - p_prev[0],
            p_cur[1] - p_prev[1],
            0.0
        ], dtype=np.float32)

        # Quãng đường di chuyển trong frame này (theo XY)
        dist = np.linalg.norm(tangent[:2])

        # Nếu sphere di chuyển đủ xa mới tính xoay (tránh lỗi khi đứng yên)
        if dist > 1e-6:
            # Trục quay vuông góc với hướng di chuyển (theo quy tắc bàn tay phải)
            axis = np.array([-tangent[1], tangent[0], 0.0], dtype=np.float32)
            axis /= np.linalg.norm(axis)  # chuẩn hóa

            # Góc quay (rad): quãng đường / bán kính
            angle_rad = dist / max(sphere.radius, 1e-6)

            # Ma trận xoay quanh trục vừa tính
            # angle_rad đã là radian rồi, không cần chuyển đổi thêm
            rot_inc = rotate(axis, radians=angle_rad)

            # Cộng dồn ma trận xoay vào sphere hiện tại
            if sphere_id == 0:
                viewer.sphere0_rot = rot_inc @ viewer.sphere0_rot
            else:
                viewer.sphere1_rot = rot_inc @ viewer.sphere1_rot

        # Ma trận Model = Dịch chuyển + Xoay
        model = translate(pos) @ rot_mat

    # ----------------------------------------------------------------------
    # 4️⃣ Nếu simple=True → chỉ dịch chuyển (không xoay)
    # ----------------------------------------------------------------------
    else:
        model = translate(pos)

    # ----------------------------------------------------------------------
    # 5️⃣ Vẽ sphere với ma trận biến đổi đầy đủ
    # ----------------------------------------------------------------------
    sphere.draw(projection, view, model)
