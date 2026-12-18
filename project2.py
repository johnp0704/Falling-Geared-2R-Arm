"""
ME5250 Project 2, Option 2: falling 2R arm with geared motors, Lagrangian dynamics vs. MuJoCo.

Convention: arm in the x-z plane, theta is CCW from +x, gravity -z.
Outputs: printed values, D3_case_a.png, D3_case_b.png, D3_case_c.png, D4_residuals.png, D5_energy.png, D6_gear_ratio.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg") #save figures without opening windows
import matplotlib.pyplot as plt
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))

# Parameters
G = 50 #gear ratio
I_R = 1.0e-5 #rotor inertia (kg m^2)
KT = KB = 0.03 #torque constant (N m/A) = back-EMF constant (V s/rad)
R = 1.0 #winding resistance (ohm)
L, MASS, RAD = 1.0, 1.0, 0.01 #link length (m), mass (kg), cylinder radius (m)
LC = L / 2 #center of mass at mid-length
IC = MASS*(L**2 / 12 + RAD**2 / 4) #solid cylinder about its CoM for MuJoCo
GRAV = 9.81 #gravity
DT, T_END, T_SWITCH = 1e-3, 10.0, 1.0 #time step, sim length, case (c) switch time (s)

# D1 MuJoCo model
def arm2r_xml(G): #in-line xml construction
    return f"""
<mujoco model="2R geared">
  <option timestep="{DT}" integrator="RK4">
    <flag energy="enable"/>
  </option>
  <default>
    <joint type="hinge" axis="0 -1 0" armature="{G**2*I_R}"/>
    <geom type="cylinder" size="{RAD}" mass="{MASS}" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="link1">
      <joint name="j1"/>
      <geom fromto="0 0 0 {L} 0 0"/>
      <body name="link2" pos="{L} 0 0">
        <joint name="j2"/>
        <geom fromto="0 0 0 {L} 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor1" joint="j1" gear="{G}"/>
    <motor name="motor2" joint="j2" gear="{G}"/>
  </actuator>
</mujoco>"""

circuit = {"G": G, "V": np.zeros(2), "open": False} #what the motor leads see this step

def current(qd, V, G, open_leads):
    if open_leads:
        return np.zeros(2)
    return (V - KB*G*qd) / R #i

def motor_callback(model, data):
    data.ctrl[:] = KT*current(data.qvel, circuit["V"], circuit["G"], circuit["open"]) #motor torque kt i, gear G makes tau = G kt i

def simulate(case, G):
    model = mujoco.MjModel.from_xml_string(arm2r_xml(G))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    V_hold = R*data.qfrc_bias / (G*KT) #at rest qfrc_bias = g(0), so tau = G kt V/R balances gravity
    circuit.update(G=G, open=(case == "a")) #store G, open leads only for case a
    n = int(round(T_END / DT)) + 1
    t = np.arange(n)*DT #time vector
    q, qd, qdd, i, V, E = (np.zeros((n, 2)) for _ in range(6)) #theta, theta_dot, theta_ddot, current, voltage, energy
    mujoco.set_mjcb_control(motor_callback) #callback
    for k in range(n): 
        held = case == "c" and t[k] < T_SWITCH - DT / 2 #should the arm be holding in this moment?
        circuit["V"] = V_hold if held else np.zeros(2) #voltage over the next step, shorted leads are V = 0
        mujoco.mj_forward(model, data) #runs the callback and fills qacc at this state
        q[k], qd[k], qdd[k], E[k] = data.qpos, data.qvel, data.qacc, data.energy #record data
        i[k], V[k] = current(data.qvel, circuit["V"], G, circuit["open"]), circuit["V"] #record data
        mujoco.mj_step(model, data) #advance time step
    mujoco.set_mjcb_control(None) #unregister callback
    return dict(t=t, q=q, qd=qd, qdd=qdd, i=i, V=V, E=E.sum(1), V_hold=V_hold) #return info

# D2 derived equations: M(th) thdd + c(th, thd) + g(th) = G kt i
def M_mat(th, G, full=True):
    c2 = np.cos(th[1])
    M11 = 2*IC + MASS*LC**2 + MASS*(L**2 + LC**2 + 2*L*LC*c2)
    M12 = IC + MASS*(LC**2 + L*LC*c2)
    M22 = IC + MASS*LC**2
    rotors = G**2*I_R*np.eye(2) #armature: rotor 1 spins at G*thd1, rotor 2 at G*thd2 relative to link 1
    if full:
        rotors += I_R*np.array([[1, G], [G, 0]]) #rotor 2 rides on link 1, so it really spins at thd1 + G*thd2
    return np.array([[M11, M12], [M12, M22]]) + rotors

def c_vec(th, thd): #coriolis and centripetal velocity terms
    h = MASS*L*LC*np.sin(th[1])
    return np.array([-h*(2*thd[0]*thd[1] + thd[1]**2), h*thd[0]**2])

def g_vec(th): #gravity torques
    return GRAV*np.array([(MASS*LC + MASS*L)*np.cos(th[0]) + MASS*LC*np.cos(th[0] + th[1]), MASS*LC*np.cos(th[0] + th[1])])

def residual(s, G, full): #residual at every time step (standard form M*theta_ddot + c + g - G*kt*i)
    return np.array([M_mat(s["q"][k], G, full) @ s["qdd"][k] + c_vec(s["q"][k], s["qd"][k]) + g_vec(s["q"][k])
                     - G*KT*s["i"][k] for k in range(len(s["t"]))])

if __name__ == "__main__":
    # D1 check the model against the derived equations at a moving state
    model = mujoco.MjModel.from_xml_string(arm2r_xml(G)) #load model
    data = mujoco.MjData(model) #load data
    th, thd = np.array([0.5, -1.0]), np.array([1.5, -2.0]) #set joint velocities and angles
    data.qpos[:], data.qvel[:] = th, thd #data
    mujoco.mj_forward(model, data) #run forward dynamics
    M_mj = np.zeros((2, 2)) #M matrix from MuJoCo
    try:
        mujoco.mj_fullM(model, data, M_mj) #MuJoCo 4, I have this version
    except TypeError:
        mujoco.mj_fullM(model, M_mj, data.qM) #MuJoCo 3, lecture used this version
    print("D1 max |M_mujoco - M_derived(armature)| =", np.abs(M_mj - M_mat(th, G, full=False)).max())
    print("D1 max |qfrc_bias - (c + g)| =", np.abs(data.qfrc_bias - c_vec(th, thd) - g_vec(th)).max())

    # D3 simulate three cases
    labels = {"a": "(a) open leads", "b": "(b) shorted leads", "c": "(c) held, shorted at t=1 s"} #case labels
    sims = {case: simulate(case, G) for case in "abc"} #simulations
    print("\nD3 holding voltages for case (c):", sims["c"]["V_hold"], "V") #holding voltages
    for case, s in sims.items(): #for each case and simulation
        fig, axs = plt.subplots(4, 1, figsize=(7, 8), sharex=True) #set up figures

        #Plotting
        for ax, key, ylabel in zip(axs, ["q", "qd", "qdd", "i"], ["theta (rad)", "thetadot (rad/s)", "thetaddot (rad/s^2)", "current (A)"]): #for each plot
            ax.plot(s["t"], s[key][:, 0], label="joint 1")
            ax.plot(s["t"], s[key][:, 1], label="joint 2")
            ax.set_ylabel(ylabel)
            ax.grid()
        axs[0].legend()
        axs[0].set_title(f"{labels[case]}")
        axs[-1].set_xlabel("t (s)")
        fig.savefig(os.path.join(HERE, f"D3_case_{case}.png"), bbox_inches="tight") #save figures

    # D4 residuals of the derived equations on the MuJoCo time series
    fig, axs = plt.subplots(3, 2, figsize=(10, 8), sharex=True) #set up figures
    print() #newline for formatting answers
    for row, (case, s) in enumerate(sims.items()): #for each case and simulation
        r_arm, r_full = residual(s, G, full=False), residual(s, G, full=True) #find residuals with full=False, then True
        print(f"D4 {labels[case]}: max |r| armature terms only = {np.abs(r_arm).max(0)}, all rotor terms = {np.abs(r_full).max(0)} N m")

    #Plotting
        axs[row, 0].semilogy(s["t"], np.abs(r_arm) + 1e-17) #+1e-17 so exact zeros still plot
        axs[row, 1].plot(s["t"], r_full)
        axs[row, 0].set_ylabel(f"{labels[case]}\nresidual (N m)")
        for ax in axs[row]:
            ax.grid()
    axs[0, 0].set_title("armature terms only (what MuJoCo models)")
    axs[0, 1].set_title("all rotor terms (D2)")
    axs[0, 1].legend(["joint 1", "joint 2"])
    axs[-1, 0].set_xlabel("t (s)")
    axs[-1, 1].set_xlabel("t (s)")
    fig.savefig(os.path.join(HERE, "D4_residuals.png"), bbox_inches="tight")

    # D5 Energy
    fig, axs = plt.subplots(3, 1, figsize=(7, 8), sharex=True) #set up figures
    print() #newline for formatting answers
    for ax, (case, s) in zip(axs, sims.items()): #for each case and simulation
        dE = s["E"] - s["E"][0] #delta E
        heat = np.concatenate([[0], np.cumsum((s["i"][:-1]**2*R).sum(1))])*DT #rectangle rule from the start of each step
        work = np.concatenate([[0], np.cumsum((s["V"][:-1]*s["i"][:-1]).sum(1))])*DT
        print(f"D5 {labels[case]}: max |dE + int i^2R - int Vi| = {np.abs(dE + heat - work).max():.2e} J")
        
    #Plotting
        ax.plot(s["t"], dE, label="dE")
        ax.plot(s["t"], heat, label="int i^2 R dt")
        ax.plot(s["t"], work, label="int V i dt")
        ax.plot(s["t"], dE + heat - work, "k--", label="dE + int i^2 R dt - int V i dt")
        ax.set_ylabel(f"{labels[case]}\nenergy (J)")
        ax.grid()
    axs[0].legend()
    axs[-1].set_xlabel("t (s)")
    fig.savefig(os.path.join(HERE, "D5_energy.png"), bbox_inches="tight")

    V_hold = sims["c"]["V_hold"] #hold voltages
    print("\nD5 power to hold the arm still: P = V^2/R =", V_hold**2 / R, "W, total", (V_hold**2 / R).sum(), "W")

    # D6 case (b) at three gear ratios
    print("\nD6 link-only M at theta = 0:", M_mat(np.zeros(2), 0, full=False).round(3).tolist())
    fig, axs = plt.subplots(2, 1, figsize=(7, 6), sharex=True) #set up figures
    print() #newline for formatting answers
    for g in [10, 50, 100]: #for each of the gear ratios
        s = simulate("b", g) #simulate at gear ratios
        print(f"D6 G = {g}: reflected inertia G^2 I_r = {g**2*I_R:.3f} kg m^2, back-EMF damping G^2 kt kb/R = {g**2*KT*KB / R:.2f} N m s/rad")
        
    #Plotting
        axs[0].plot(s["t"], s["q"][:, 0], label=f"G = {g}")
        axs[1].plot(s["t"], s["q"][:, 1])
    axs[0].set_ylabel("theta1 (rad)")
    axs[1].set_ylabel("theta2 (rad)")
    axs[0].set_title("(b) shorted leads at three gear ratios")
    axs[0].legend()
    axs[1].set_xlabel("t (s)")
    for ax in axs:
        ax.grid()
    fig.savefig(os.path.join(HERE, "D6_gear_ratio.png"), bbox_inches="tight")