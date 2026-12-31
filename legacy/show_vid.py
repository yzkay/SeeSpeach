import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

def show_random_video_from_dataset(X, Y=None, interval=50):
    """
    X: tensor (T, F) or (B, T, F)
    Y: label (optional)
    """
    if X.ndim == 3:
        idx = np.random.randint(0, X.shape[0])
        X = X[idx]
        if Y is not None:
            Y = Y[idx]

    if torch.is_tensor(X):
        X = X.cpu().numpy()

    T, F = X.shape
    num_landmarks = F // 3
    valid = np.any(X != 0, axis=1)
    X = X[valid]
    T = len(X)
    coords = X.reshape(T, num_landmarks, 3)

    # ---- matplotlib animation ----
    fig, ax = plt.subplots(figsize=(4, 4))
    scat = ax.scatter(coords[0][:, 0], coords[0][:, 1], s=8)
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    title = f"Label: {Y}" if Y is not None else ""
    ax.set_title(title)

    def update(t):
        scat.set_offsets(coords[t][:, :2])
        ax.set_xlabel(f"Frame {t}")
        return scat,

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    plt.close(fig)
    return HTML(anim.to_jshtml())
