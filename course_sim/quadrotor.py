"""
Air Mobility Project- 16665
Author: Guanya Shi
guanyas@andrew.cmu.edu
"""

import numpy as np
import meshcat
import meshcat.geometry as geometry
import meshcat.transformations as tf
import matplotlib.pyplot as plt
from time import sleep
from math_utils import *
from scipy.spatial.transform import Rotation
import argparse


class Quadrotor:
    def __init__(self):
        # parameters
        self.m = 0.027  # kg
        self.J = np.diag([8.571710e-5, 8.655602e-5, 15.261652e-5])  # inertia matrix
        self.J_inv = np.linalg.inv(self.J)
        self.arm = 0.0325  # arm length
        self.t2t = 0.006  # thrust to torque ratio
        self.g = 9.81  # gravity

        # control actuation matrix
        self.B = np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [-self.arm, -self.arm, self.arm, self.arm],
                [-self.arm, self.arm, self.arm, -self.arm],
                [-self.t2t, self.t2t, -self.t2t, self.t2t],
            ]
        )
        self.B_inv = np.linalg.inv(self.B)

        # noise level
        self.sigma_t = 0.25
        self.sigma_r = 0.25

        # disturbance and its estimation
        self.d = np.array([0.0, 0, 0])
        self.d_hat = np.array([0.0, 0, 0])

        # initial state
        self.p = np.array([0.0, 0, 0])
        self.v = np.array([0.0, 0, 0])
        self.R = np.eye(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.omega = np.array([0.0, 0, 0])
        self.euler_rpy = np.array([0.0, 0, 0])

        # initial control (hovering)
        self.u = np.array([1, 1, 1, 1]) * self.m * self.g / 4.0

        # control limit for each rotor (N)
        self.umin = 0.0
        self.umax = 0.012 * self.g

        # total time and discretizaiton step
        self.dt = 0.01
        self.step = 0
        self.t = 0.0

    def reset(self):
        self.sigma_t = 0.25
        self.sigma_r = 0.25
        self.d = np.array([0.0, 0, 0])
        self.p = np.array([0.0, 0, 0])
        self.v = np.array([0.0, 0, 0])
        self.R = np.eye(3)
        self.q = np.array([1.0, 0, 0, 0])
        self.omega = np.array([0.0, 0, 0])
        self.euler_rpy = np.array([0.0, 0, 0])
        self.u = np.array([1, 1, 1, 1]) * self.m * self.g / 4.0
        self.step = 0
        self.t = 0.0

    def dynamics(self, u):
        """
        Problem B-1: Based on lecture 2, complete the following codes.
        Please only complete the "..." parts. Don't change other codes.
        self.u is the control input (four rotor forces).
        Hint: first convert self.u to total thrust and torque using the control actuation matrix.
        Hint: use the qintegrate function to update self.q
        """
        u = np.clip(u, self.umin, self.umax)
        self.u = np.clip(u, self.umin, self.umax)

        # convert four rotor thrusts to total thrust and torque
        thrust_torque = np.matmul(self.B, self.u)

        T = thrust_torque[0]
        tau = thrust_torque[1:4]

        pdot = self.v

        gravity = np.array([0.0, 0.0, -self.g])
        e3 = np.array([0.0, 0.0, 1.0])

        vdot = gravity + (T / self.m) * (np.matmul(self.R, e3))
        omegadot = np.matmul(
            self.J_inv, (tau - np.cross(self.omega, np.matmul(self.J, self.omega)))
        )

        self.p += self.dt * pdot
        self.v += self.dt * vdot + self.dt * (
            self.sigma_t * np.random.normal(size=3) + self.d
        )
        self.q = qintegrate(self.q, self.omega, self.dt)
        self.R = qtoR(self.q)
        self.omega += self.dt * omegadot + self.dt * self.sigma_r * np.random.normal(
            size=3
        )
        self.euler_rpy = Rotation.from_matrix(self.R).as_euler("xyz")

        self.t += self.dt
        self.step += 1

    def cascaded_control(self, p_d, v_d, a_d, yaw_d):
        """
        Problem B-2: Based on lecture 3, complete the following codes.
        Please only complete the "..." parts. Don't change other codes.
        Your goal is to develop a cascaded controller to track a trajectory (p_d, v_d, a_d, yaw_d).
        Hint for gain tuning: position control gain is smaller (1-10);
        Attitude control gain is bigger (10-200).
        """

        # # GAINS for SETPOINT
        # # position control (TODO: Tune this after verifying controller)
        # K_P = 5.0
        # K_D = 4.0

        # # attitude control (TODO: Tune this after verifying controller)
        # K_Ptau = 80.0
        # K_Dtau = 12.0

        # # GAINS for SPIRAL TRAJ 1
        # # position control (TODO: Tune this after verifying controller)
        # K_P = 8.0
        # K_D = 4.5

        # # attitude control (TODO: Tune this after verifying controller)
        # K_Ptau = 150.0
        # K_Dtau = 18.0

        # # GAINS for SPIRAL TRAJ 2
        # # position control (TODO: Tune this after verifying controller)
        # K_P = 10.0
        # K_D = 6.0

        # # attitude control (TODO: Tune this after verifying controller)
        # K_Ptau = 130.0
        # K_Dtau = 22.0

        # Outer-loop position control
        gravity = np.array([0.0, 0.0, -self.g])

        f_d = -gravity - K_P * (self.p - p_d) - K_D * (self.v - v_d) + a_d

        # Desired thrust direction
        f_norm = np.linalg.norm(f_d)

        if f_norm < 1e-8:
            z_d = np.array([0.0, 0.0, 1.0])
        else:
            z_d = f_d / f_norm

        # Desired horizontal heading from yaw
        x_heading = np.array([np.cos(yaw_d), np.sin(yaw_d), 0.0])

        # Construct orthonormal desired body axes
        y_d = np.cross(z_d, x_heading)
        y_norm = np.linalg.norm(y_d)

        if y_norm < 1e-8:
            x_heading = np.array([0.0, 1.0, 0.0])
            y_d = np.cross(z_d, x_heading)
            y_norm = np.linalg.norm(y_d)

        y_d = y_d / y_norm
        x_d = np.cross(y_d, z_d)

        # Desired orientation matrix
        R_d = np.column_stack((x_d, y_d, z_d))

        # STEP 4: Desired total thrust
        z_current = self.R[:, 2]

        T = self.m * np.dot(f_d, z_current)

        # Geometric attitude error
        R_e = np.matmul(R_d.T, self.R)

        e_R = 0.5 * vee(R_e - R_e.T)

        # Desired angular acceleration
        alpha = -K_Ptau * e_R - K_Dtau * self.omega

        # Convert angular acceleration to torque
        tau = np.matmul(self.J, alpha) + np.cross(
            self.omega, np.matmul(self.J, self.omega)
        )

        # Convert total thrust and torque to
        # four individual rotor thrust commands
        thrust_torque = np.concatenate(([T], tau))

        u = np.matmul(self.B_inv, thrust_torque)

        return u


    def adaptive_control(self, p_d, v_d, a_d, yaw_d):
        """
        Part B-3: Cascaded control with position integral feedback.
        Based on Lecture 4.

        self.d_hat stores the accumulated integral correction.
        self.b3_KI selects the integral gain.
        """

        # Keep the previously tuned PD gains for each task.
        if self.b3_task == "setpoint":
            K_P = 5.0
            K_D = 4.0
            K_Ptau = 80.0
            K_Dtau = 12.0

        elif self.b3_task == "spiral":
            K_P = 8.0
            K_D = 4.5
            K_Ptau = 150.0
            K_Dtau = 18.0

        else:
            raise ValueError("Unknown B-3 task")

        K_I = self.b3_KI

        # Step 1: Position and velocity tracking errors
        e_p = self.p - p_d
        e_v = self.v - v_d

        # Step 2: Integrate position error
        self.d_hat += K_I * e_p * self.dt

        # Step 3: Outer-loop PID acceleration command
        gravity = np.array([0.0, 0.0, -self.g])

        f_d = -gravity - K_P * e_p - K_D * e_v - self.d_hat + a_d

        # Step 4: Desired body z-axis
        f_norm = np.linalg.norm(f_d)

        if f_norm < 1e-8:
            z_d = np.array([0.0, 0.0, 1.0])
        else:
            z_d = f_d / f_norm

        # Step 5: Desired yaw heading
        x_heading = np.array([np.cos(yaw_d), np.sin(yaw_d), 0.0])

        # Construct desired rotation matrix
        y_d = np.cross(z_d, x_heading)
        y_norm = np.linalg.norm(y_d)

        if y_norm < 1e-8:
            x_heading = np.array([0.0, 1.0, 0.0])
            y_d = np.cross(z_d, x_heading)
            y_norm = np.linalg.norm(y_d)

        y_d = y_d / y_norm
        x_d = np.cross(y_d, z_d)

        R_d = np.column_stack((x_d, y_d, z_d))

        # Step 6: Total thrust
        T = self.m * np.dot(f_d, self.R[:, 2])

        # Step 7: Attitude error
        R_e = R_d.T @ self.R
        e_R = 0.5 * vee(R_e - R_e.T)

        # Step 8: Attitude PD controller
        alpha = -K_Ptau * e_R - K_Dtau * self.omega

        # Step 9: Required body torque
        tau = self.J @ alpha + np.cross(self.omega, self.J @ self.omega)

        # Step 10: Convert to four rotor thrust commands
        u = self.B_inv @ np.concatenate(([T], tau))

        return u


def calculate_3d_rmse(pos, pos_des):

    error = pos - pos_des

    rmse_x = np.sqrt(np.mean(error[:, 0] ** 2))
    rmse_y = np.sqrt(np.mean(error[:, 1] ** 2))
    rmse_z = np.sqrt(np.mean(error[:, 2] ** 2))

    rmse_total = np.sqrt(np.mean(np.sum(error**2, axis=1)))

    print(f"X RMSE: {rmse_x:.4f} m")
    print(f"Y RMSE: {rmse_y:.4f} m")
    print(f"Z RMSE: {rmse_z:.4f} m")
    print(f"Total position RMSE: {rmse_total:.4f} m")

    return rmse_total


def calculate_3d_setpoint_metrics(pos, p_d, dt):
    """
    90% rise time and maximum overshoot
    for all three position axes.
    """

    print("\n--- SETPOINT PERFORMANCE ---")

    for axis, name in enumerate(["X", "Y", "Z"]):

        values = pos[:, axis]
        start = values[0]
        target = p_d[axis]

        change = target - start

        if np.isclose(change, 0.0):
            deviation = np.max(np.abs(values - target))
            print(f"{name} maximum deviation: " f"{deviation:.4f} m")
            continue

        # 90% of commanded displacement
        threshold = start + 0.9 * change

        if change > 0:
            reached = np.where(values >= threshold)[0]

            overshoot = max(0.0, np.max(values) - target)

        else:
            reached = np.where(values <= threshold)[0]

            overshoot = max(0.0, target - np.min(values))

        if len(reached) > 0:
            rise_time = reached[0] * dt
            print(f"{name} 90% rise time: " f"{rise_time:.3f} s")
        else:
            print(f"{name} 90% rise time: " "Not reached")

        overshoot_pct = 100.0 * overshoot / abs(change)

        print(
            f"{name} maximum overshoot: "
            f"{overshoot:.4f} m "
            f"({overshoot_pct:.2f}%)"
        )


def plot(time, pos, vel, control, euler_rpy, omega, pos_des, save_path=None):
    plt.figure(figsize=(20, 4))
    plt.subplot(1, 5, 1)
    colors = ["tab:blue", "tab:orange", "tab:green"]
    names = ["x", "y", "z"]
    for i in range(3):
        plt.plot(time, pos[:, i], color=colors[i], label=names[i] + " actual")
        plt.plot(
            time, pos_des[:, i], "--", color=colors[i], label=names[i] + " desired"
        )
    plt.xlabel("time (s)")
    plt.ylabel("pos (m)")
    plt.legend()
    plt.subplot(1, 5, 2)
    plt.plot(time, vel)
    plt.xlabel("time (s)")
    plt.ylabel("vel (m/s)")
    plt.legend(["x", "y", "z"])
    plt.subplot(1, 5, 3)
    plt.plot(time, control)
    plt.xlabel("time (s)")
    plt.ylabel("control (N)")
    plt.legend(["1", "2", "3", "4"])
    plt.subplot(1, 5, 4)
    plt.plot(time, euler_rpy)
    plt.xlabel("time (s)")
    plt.legend(["roll (rad)", "pitch (rad)", "yaw (rad)"])
    plt.subplot(1, 5, 5)
    plt.plot(time, omega)
    plt.xlabel("time (s)")
    plt.ylabel("angular rate (rad/s)")
    plt.legend(["x", "y", "z"])
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print("Saved figure:", save_path)
    plt.show()


if __name__ == "__main__":
    robot = Quadrotor()
    total_time = 3 * np.pi
    total_step = int(total_time / robot.dt + 1)
    time = np.linspace(0, total_time, total_step)
    pos = np.zeros((total_step, 3))
    pos_des = np.zeros((total_step, 3))
    vel = np.zeros((total_step, 3))
    control = np.zeros((total_step, 4))
    control[0, :] = robot.u
    quat = np.zeros((total_step, 4))
    quat[0, :] = robot.q
    euler_rpy = np.zeros((total_step, 3))
    omega = np.zeros((total_step, 3))

    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=int)
    question = parser.parse_args().question

    """
	Problem B-1: system modeling
	"""
    if question == 1:
        robot.sigma_r = 0.0
        robot.sigma_t = 0.0
        for i in range(21):
            u = np.array([0.006, 0.008, 0.010, 0.012]) * 9.81
            robot.dynamics(u)
            if i % 10 == 0:
                print("************************")
                print("pos:", robot.p)
                print("vel:", robot.v)
                print("quaternion:", robot.q)
                print("omega:", robot.omega)

    """
	Problem B-2: cascaded tracking control
	"""
    # Choose "setpoint" or "spiral"
    B2_TASK = "setpoint"

    # For setpoint: "fixed" or "ramp"
    B2_YAW = "fixed"

    if question == 2:

        robot.reset()
        np.random.seed(42)

        # Store initial state
        pos[0, :] = robot.p
        vel[0, :] = robot.v
        control[0, :] = robot.u
        quat[0, :] = robot.q
        euler_rpy[0, :] = robot.euler_rpy
        omega[0, :] = robot.omega

        while robot.step < total_step - 1:

            t = robot.t

            if B2_TASK == "setpoint":

                p_d = np.array([1.0, 1.0, 1.0])
                v_d = np.zeros(3)
                a_d = np.zeros(3)

                if B2_YAW == "fixed":
                    yaw_d = 0.0

                elif B2_YAW == "ramp":
                    yaw_d = (t / total_time) * (np.pi / 3)

                else:
                    raise ValueError("Invalid yaw mode")

            elif B2_TASK == "spiral":

                p_d = np.array([np.sin(2.0 * t), np.cos(2.0 * t) - 1.0, 0.5 * t])

                v_d = np.array([2.0 * np.cos(2.0 * t), -2.0 * np.sin(2.0 * t), 0.5])

                a_d = np.array([-4.0 * np.sin(2.0 * t), -4.0 * np.cos(2.0 * t), 0.0])

                yaw_d = 0.0

            else:
                raise ValueError("Invalid B2_TASK")

            u = robot.cascaded_control(p_d, v_d, a_d, yaw_d)

            robot.dynamics(u)

            i = robot.step

            pos[i, :] = robot.p
            vel[i, :] = robot.v
            control[i, :] = robot.u
            quat[i, :] = robot.q
            euler_rpy[i, :] = robot.euler_rpy
            omega[i, :] = robot.omega

            # Store the desired position at updated time
            t_next = robot.t

            if B2_TASK == "setpoint":
                pos_des[i, :] = np.array([1.0, 1.0, 1.0])
            else:
                pos_des[i, :] = np.array(
                    [np.sin(2.0 * t_next), np.cos(2.0 * t_next) - 1.0, 0.5 * t_next]
                )

        # Initial reference
        if B2_TASK == "setpoint":
            pos_des[0, :] = [1.0, 1.0, 1.0]
        else:
            pos_des[0, :] = [0.0, 0.0, 0.0]

        print("\n========== PART B-2 ==========")
        print("Task:", B2_TASK)
        print("Yaw mode:", B2_YAW)

        calculate_3d_rmse(pos, pos_des)

        filename = f"PartB-2_{B2_TASK}_{B2_YAW}.png"

        plot(time, pos, vel, control, euler_rpy, omega, pos_des, save_path=filename)

    """
    Problem B-3: Integral control and disturbances
    """

    # ----------------------------------------
    # EXPERIMENT CONFIGURATION
    # ----------------------------------------

    # Choose "setpoint" or "spiral"
    B3_TASK = "spiral"

    # Choose "constant" or "time_varying"
    B3_DISTURBANCE = "time_varying"

    # Try 0.5 and 1.0 for B-3.1
    B3_KI = 2.8

    if question == 3:

        robot.reset()

        # Important: clear integral history
        robot.d_hat = np.zeros(3)

        # Pass experiment configuration to controller
        robot.b3_task = B3_TASK
        robot.b3_KI = B3_KI

        # Use same random sequence for fair comparisons
        np.random.seed(42)

        # Initial state and desired position
        pos[0, :] = robot.p
        vel[0, :] = robot.v
        control[0, :] = robot.u
        quat[0, :] = robot.q
        euler_rpy[0, :] = robot.euler_rpy
        omega[0, :] = robot.omega

        if B3_TASK == "setpoint":
            pos_des[0, :] = [1.0, 1.0, 1.0]
        else:
            pos_des[0, :] = [0.0, 0.0, 0.0]

        # ----------------------------------------
        # SIMULATION
        # ----------------------------------------

        while robot.step < total_step - 1:

            t = robot.t

            # Select disturbance
            if B3_DISTURBANCE == "constant":

                robot.d = np.array([0.5, 0.5, 1.0])

            elif B3_DISTURBANCE == "time_varying":

                robot.d = np.array([0.5, np.sin(t), np.cos(np.sqrt(2.0) * t)])

            else:
                raise ValueError("Invalid disturbance type")

            # Desired trajectory
            if B3_TASK == "setpoint":

                p_d = np.array([1.0, 1.0, 1.0])
                v_d = np.zeros(3)
                a_d = np.zeros(3)

            elif B3_TASK == "spiral":

                p_d = np.array([np.sin(2.0 * t), np.cos(2.0 * t) - 1.0, 0.5 * t])

                v_d = np.array([2.0 * np.cos(2.0 * t), -2.0 * np.sin(2.0 * t), 0.5])

                a_d = np.array([-4.0 * np.sin(2.0 * t), -4.0 * np.cos(2.0 * t), 0.0])

            else:
                raise ValueError("Invalid B3_TASK")

            # Desired yaw is zero for both tasks
            yaw_d = 0.0

            # Adaptive / integral controller
            u = robot.adaptive_control(p_d, v_d, a_d, yaw_d)

            # Simulate disturbed quadrotor
            robot.dynamics(u)

            # Store actual states
            i = robot.step

            pos[i, :] = robot.p
            vel[i, :] = robot.v
            control[i, :] = robot.u
            quat[i, :] = robot.q
            euler_rpy[i, :] = robot.euler_rpy
            omega[i, :] = robot.omega

            # Store reference at UPDATED time
            t_next = robot.t

            if B3_TASK == "setpoint":

                pos_des[i, :] = [1.0, 1.0, 1.0]

            else:

                pos_des[i, :] = np.array(
                    [np.sin(2.0 * t_next), np.cos(2.0 * t_next) - 1.0, 0.5 * t_next]
                )

        # ----------------------------------------
        # NUMERICAL RESULTS
        # ----------------------------------------

        print("\n========== PART B-3 ==========")
        print("Task:", B3_TASK)
        print("Disturbance:", B3_DISTURBANCE)
        print("Integral gain:", B3_KI)

        calculate_3d_rmse(pos, pos_des)

        # Rise time and overshoot for setpoint only
        if B3_TASK == "setpoint":
            calculate_3d_setpoint_metrics(pos, pos_des[-1], robot.dt)

        print("Final disturbance estimate:", robot.d_hat)

        # ----------------------------------------
        # SAVE FIGURES
        # ----------------------------------------

        gain_tag = str(B3_KI).replace(".", "p")

        filename = f"PartB-3_{B3_TASK}_" f"{B3_DISTURBANCE}_KI_{gain_tag}.png"

        plot(time, pos, vel, control, euler_rpy, omega, pos_des, save_path=filename)

    # """
    # Animation using meshcat
    # """
    # vis = meshcat.Visualizer()
    # vis.open()

    # vis["/Cameras/default"].set_transform(
    #     tf.translation_matrix([0, 0, 0]).dot(
    #         tf.euler_matrix(0, np.radians(-30), -np.pi / 2)
    #     )
    # )

    # vis["/Cameras/default/rotated/<object>"].set_transform(
    #     tf.translation_matrix([1, 0, 0])
    # )

    # vis["Quadrotor"].set_object(geometry.StlMeshGeometry.from_file("./crazyflie2.stl"))

    # vertices = np.array([[0, 0.5], [0, 0], [0, 0]]).astype(np.float32)
    # vis["lines_segments"].set_object(
    #     geometry.Line(
    #         geometry.PointsGeometry(vertices),
    #         geometry.MeshBasicMaterial(color=0xFF0000, linewidth=100.0),
    #     )
    # )

    # while True:
    #     for i in range(total_step):
    #         vis["Quadrotor"].set_transform(
    #             tf.translation_matrix(pos[i]).dot(tf.quaternion_matrix(quat[i]))
    #         )
    #         vis["lines_segments"].set_transform(
    #             tf.translation_matrix(pos[i]).dot(tf.quaternion_matrix(quat[i]))
    #         )
    #         sleep(robot.dt)
