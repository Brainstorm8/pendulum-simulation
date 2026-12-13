#The goal of this project is to model and visualize a damped pendulum free response and a constant input response

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import math

from matplotlib.animation import FuncAnimation

#thetadot = omega

#omegadot = u - mglcos(theta)  - b * thetadot

class pendulum():
    def __init__(self, I, m, l, b, u = 0):
        self._I = I #moment of intertia with respect to pivot
        self._m = m #total mass of system
        self._l = l #length from pivot to center of gravity

        self._b = b #rotational damping coefficient 
        
        self._u = u #forced input
        
        self._g = 10

    def sim_traj(self, x0, runtime, n):
        num_timesteps = n
        times = np.linspace(0, runtime, num_timesteps)
        timestep = times[1] - times[0]

        #x0 = (theta0, omega0)
        
        solutions = solve_ivp(self.calculate_derivatives, [0, runtime], x0, t_eval = times)
        #or you can run this in a loop until runtime, with  nextstate = solve_ivp(self.calculate_derivatives, [t, t+timestep], previousstate)
        return solutions.y
        

    def calculate_derivatives(self, t, x):
        thetadot = x[1]
        omegadot = (self._u - self._m*self._g*self._l*math.cos(x[0]) - self._b * x[1])/self._I

        xdot = [thetadot, omegadot]

        return xdot

    def display_StateTrajectory(self, x0, t, n):
        states = self.sim_traj(x0, t, n) 
        angular_positions = states[0]
        angular_velocities = states[1]

        plt.plot(angular_positions, angular_velocities)
        plt.title("State Graph")
        plt.xlabel("Theta")
        plt.ylabel("Omega")

        plt.show()
        
    def animate_pendulum(self, x0, runtime, n):
        states = self.sim_traj(x0, runtime, n)
        theta = states[0]
        omega = states[1]

        # Convert polar (l, theta) to Cartesian (x, y) matching your cos(theta) gravity convention
        bob_x = self._l * np.cos(theta)
        bob_y = self._l * np.sin(theta)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

        # Left subplot: Physical Pendulum
        limit = self._l * 1.2
        ax1.set_xlim(-limit, limit)
        ax1.set_ylim(-limit, limit)
        ax1.set_aspect('equal')
        ax1.grid(True)
        ax1.set_title("Pendulum Motion")
        ax1.plot(0, 0, 'ko', markersize=6)  # Fixed pivot point
        rod, = ax1.plot([], [], 'o-', lw=2, markersize=10, color='#1f77b4')

        # Right subplot: Live Phase Portrait (Theta vs. Omega)
        ax2.set_xlim(np.min(theta) - 0.5, np.max(theta) + 0.5)
        ax2.set_ylim(np.min(omega) - 0.5, np.max(omega) + 0.5)
        ax2.grid(True)
        ax2.set_title("Phase Portrait")
        ax2.set_xlabel("Theta (rad)")
        ax2.set_ylabel("Omega (rad/s)")
        phase_trace, = ax2.plot([], [], '-', lw=1.5, color='#ff7f0e', alpha=0.7)
        phase_dot, = ax2.plot([], [], 'ro', markersize=6)

        def update(frame):
            # Update pendulum rod and bob
            rod.set_data([0, bob_x[frame]], [0, bob_y[frame]])
            # Update phase space trajectory and current state marker
            phase_trace.set_data(theta[:frame + 1], omega[:frame + 1])
            phase_dot.set_data([theta[frame]], [omega[frame]])
            return rod, phase_trace, phase_dot

        # Match playback speed roughly to real time (interval in milliseconds)
        interval_ms = (runtime / n) * 1000
        # Keep a reference (self.anim) so Python's garbage collector doesn't kill the animation
        self.anim = FuncAnimation(fig, update, frames=n, interval=interval_ms, blit=True)
        plt.tight_layout()
        plt.show()


joint1 = pendulum(1, 2, 1, 1, 0)

joint1.display_StateTrajectory([2,0], 10, 500) #initial pos: 10, initial vel: 0, runtime: 10, timesteps: 100
joint1.animate_pendulum([2, 0], 10, 500)




    
        
        