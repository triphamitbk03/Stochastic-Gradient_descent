import numpy as np

def generate_normals(vertices, indices):
    normals = np.zeros((len(vertices), 3), dtype=np.float32)
    for i in range(2, len(indices)):
        v1 = vertices[indices[i-2]]
        v2 = vertices[indices[i-1]]
        v3 = vertices[indices[i]]
        normal = np.cross(v2-v1, v3-v1)
        length = np.linalg.norm(normal)
        if length > 0:
            normal /= length
            normals[indices[i-2]] += normal
            normals[indices[i-1]] += normal
            normals[indices[i]] += normal
    # normals /= np.linalg.norm(normals, axis=1).reshape(-1, 1)
    normals_len = np.linalg.norm(normals, axis=1) #magnitude of each normal to normalize
    # add small epsilon to avoid division by zero
    normals_len[normals_len == 0] = 1e-7
    normals /= normals_len.reshape(-1, 1)
    return normals

def generate_normals2(vertices, indices):
    normals = np.zeros((len(vertices), 3), dtype=np.float32)
    eps = 1e-7

    indices = indices[:len(indices)//3*3]
    # Duyệt qua từng tam giác (giả sử mesh được định nghĩa theo triplets)
    for i in range(0, len(indices), 3):
        i1, i2, i3 = indices[i:i+3]
        v1, v2, v3 = vertices[i1], vertices[i2], vertices[i3]

        # Hai vector tiếp tuyến (tangent vectors)
        t1 = v2 - v1
        t2 = v3 - v1

        # Tìm vector pháp tuyến bằng cách tìm vector vuông góc với t1, t2 mà KHÔNG dùng cross product
        # Giải hệ: [t1; t2] · n = 0
        A = np.vstack((t1, t2))
        _, _, vh = np.linalg.svd(A)  # phân rã SVD
        normal = vh[-1]  # vector tương ứng với giá trị singular nhỏ nhất

        # Chuẩn hóa
        length = np.linalg.norm(normal)
        if length > eps:
            normal /= length

        # Cộng dồn vào mỗi đỉnh
        normals[i1] += normal
        normals[i2] += normal
        normals[i3] += normal

    # Chuẩn hóa tất cả các normal đỉnh
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = eps
    normals /= lengths[:, None]

    return normals

