import numpy as np

def waveEquationSolver(dx=0.02, dt=0.01, tmin=0.0, tmax=5.0,
                       xmin=0.0, xmax=5.0, c=1.0):
    """
    Solves the 1D wave equation u_tt = c^2 u_xx using finite differences.
    Parameters:
    dx: step in space
    dt: step in time
    tmin: Start time
    tmax: End time
    xmin: Starting Position
    xmax: Ending Position
    c: Wave Speed
    Returns:
        u: numpy array of shape (nx, nt) containing wave values
        x_vals: numpy array of spatial positions
        t_vals: numpy array of time steps
    """

    # Courant number squared
    rsq = (c*dt/dx)**2

    # Number of spatial and temporal points
    nx = int((xmax - xmin)/dx) + 1
    nt = int((tmax - tmin)/dt) + 2

    # Spatial and temporal grids
    x_vals = np.linspace(xmin, xmax, nx)
    t_vals = np.linspace(tmin, tmax, nt)

    # Initialize solution array
    u = np.zeros((nx, nt))

    # Initial condition: sine wave
    for i in range(nx):
        x = xmin + i*dx
        u[i,0] = np.sin(2*np.pi*x)

    # Boundary conditions
    u[0,0] = 0
    u[-1,0] = 0

    # First time step (special formula)
    for i in range(1, nx-1):
        u[i,1] = u[i,0] + 0.5*rsq*(u[i-1,0] - 2*u[i,0] + u[i+1,0])

    # Main time-stepping loop
    for n in range(1, nt-1):
        for i in range(1, nx-1):
            u[i,n+1] = 2*u[i,n] - u[i,n-1] + rsq*(u[i-1,n] - 2*u[i,n] + u[i+1,n])

    return u, x_vals, t_vals