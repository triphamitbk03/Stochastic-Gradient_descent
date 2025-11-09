import torch
from draw_traj import Linear
from models.model import get_trajectory

def init_trajectories(SIZE, learning_rate, max_steps, tol):
    #create two trajectories with different starting points
    x0, y0 = -SIZE * 0.15, -SIZE * 0.05
    x1, y1 = SIZE * 0.2, SIZE * 0.1
    tx0, ty0 = torch.tensor([[x0]], dtype=torch.float32, requires_grad=True), torch.tensor([[y0]], dtype=torch.float32, requires_grad=True)
    tx1, ty1 = torch.tensor([[x1]], dtype=torch.float32, requires_grad=True), torch.tensor([[y1]], dtype=torch.float32, requires_grad=True)
    traj0, _ = get_trajectory(tx0, ty0, size=SIZE, lr=learning_rate, max_steps=max_steps, tol=tol)
    traj1, _ = get_trajectory(tx1, ty1, size=SIZE, lr=learning_rate * 1.5, max_steps=int(max_steps * 0.6), tol=tol)
    traj_drawable_0 = Linear(traj0, 'resources/shaders/phong.vert', 'resources/shaders/phong.frag', color=[1,1,1]).setup()
    traj_drawable_1 = Linear(traj1, 'resources/shaders/phong.vert', 'resources/shaders/phong.frag', color=[1,1,1]).setup()
    return (traj0, traj1), (traj_drawable_0, traj_drawable_1)

def recompute_trajectory(viewer):
    tx0 = torch.tensor([[viewer.init_x]], dtype=torch.float32, requires_grad=True)
    ty0 = torch.tensor([[viewer.init_y]], dtype=torch.float32, requires_grad=True)
    traj0, _ = get_trajectory(tx0, ty0, size=10, lr=viewer.learning_rate, max_steps=int(viewer.max_steps), tol=viewer.tol)
    viewer.traj_drawable_0 = Linear(traj0, 'resources/shaders/phong.vert', 'resources/shaders/phong.frag', color=[1,1,1]).setup()
    viewer.traj0 = traj0
    viewer.traj_len0 = len(traj0)
    viewer.frame = 0
