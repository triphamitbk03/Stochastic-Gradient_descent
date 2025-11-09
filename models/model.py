import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from libs.transform import *

def gen_function(x, y, num_gaussians=60, seed=93):
    """
    Smoothed multi-Gaussian landscape (inspired by generate_function).
    Creates hills and valleys with balanced amplitude and random widths.
    """
    # reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    z = torch.zeros_like(x)
    for _ in range(num_gaussians):
        cx = torch.tensor(np.random.uniform(-5, 5), dtype=torch.float32, device=x.device)
        cy = torch.tensor(np.random.uniform(-5, 5), dtype=torch.float32, device=x.device)
        amp = torch.tensor(np.random.uniform(-3, 3), dtype=torch.float32, device=x.device)
        wx  = torch.tensor(np.random.uniform(0.5, 2.0), dtype=torch.float32, device=x.device)
        wy  = torch.tensor(np.random.uniform(0.5, 2.0), dtype=torch.float32, device=x.device)

        # Gaussian bump
        z += amp * torch.exp(-(((x - cx)/wx)**2 + ((y - cy)/wy)**2) / 2.0)

    # Optional: add gentle global curvature for depth
    z += 0.05 * (x**2 + y**2)

    return z
#import torch
print(gen_function(torch.tensor(0.0), torch.tensor(0.0)))


def get_point(size, num_edge):
    model = gen_function
    x_values = np.linspace(-size/2, size/2, num_edge)
    y_values = np.linspace(-size/2, size/2, num_edge)
    X, Y = np.meshgrid(x_values, y_values)
    Z = np.zeros_like(X)

    with torch.no_grad():
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = model(torch.tensor(X[i, j], dtype=torch.float32),
                                torch.tensor(Y[i, j], dtype=torch.float32)).item()
    return np.stack((X, Y, Z), axis=-1).reshape(-1, 3)

def get_trajectory(x, y, size=15, lr=0.04, max_steps=3000, tol=1e-6):
    model = gen_function
    
    # use SGD optimizer
    optimizer = optim.SGD([x, y], lr=lr)

    # save trajectory points to draw trajectory line
    trajectory_x, trajectory_y, trajectory_z = [], [], [] 
    gradient_x, gradient_y = [], []
    step = 0

    while True:
        optimizer.zero_grad()

        x_pre = x.clone().detach()
        y_pre = y.clone().detach()
        z = model(x, y)
        loss = z

        loss.backward()
        gradient_x.append(x.grad.item())
        gradient_y.append(y.grad.item())
        optimizer.step()

        if (len(trajectory_z) > 1 and abs(z.item() - trajectory_z[-1]) < tol) or (step > max_steps):
            break
        if x.item() < -size/2 or x.item() > size/2 or y.item() < -size/2 or y.item() > size/2:
            break

        trajectory_x.append(x_pre.item())
        trajectory_y.append(y_pre.item())
        trajectory_z.append(z.item())
        step += 1

    return (
        np.stack((trajectory_x, trajectory_y, trajectory_z), axis=-1),
        np.stack((gradient_x, gradient_y), axis=-1)
    )


if __name__ == "__main__":
    """
    # Tạo dữ liệu bề mặt
    points = get_point(size=10, num_edge=50)
    X, Y, Z = points[:,0].reshape(50,50), points[:,1].reshape(50,50), points[:,2].reshape(50,50)

    # Điểm bắt đầu ngẫu nhiên
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(-3.0, requires_grad=True)

    # Chạy gradient descent
    traj, grads = get_trajectory(x, y, size=10, optimizer='Adam', lr=0.05)

    # Vẽ
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.7)
    ax.plot(traj[:,0], traj[:,1], traj[:,2], color='r', linewidth=2)
    plt.show()
    """
    pass