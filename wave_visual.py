import matplotlib.pyplot as plt
import matplotlib.animation as animation
from IPython.display import Image

def animate_wave(u, x_vals, t_vals):
    """
    Animates a 1D wave and saves it as wave.gif.
    Returns an Image object ready to display in Jupyter.

    Parameters:
        u : numpy.ndarray
            2D array of shape (nx, nt) containing wave values
        x_vals : numpy.ndarray
            Spatial positions
        t_vals : numpy.ndarray
            Time steps
    """
    nx, nt = u.shape
    fig, ax = plt.subplots()
    line, = ax.plot(x_vals, u[:,0], lw=2)
    ax.set_xlim(x_vals[0], x_vals[-1])
    ax.set_ylim(u.min(), u.max())
    ax.set_xlabel("x")
    ax.set_ylabel("u(x,t)")

    def update(frame):
        line.set_ydata(u[:, frame])
        ax.set_title(f"t = {t_vals[frame]:.2f}")
        return line,

    ani = animation.FuncAnimation(fig, update, frames=nt, interval=30)

    # Save as GIF using Pillow (no ffmpeg needed)
    ani.save("wave.gif", writer="pillow", fps=30)
    plt.close(fig)

    return Image(filename="wave.gif")