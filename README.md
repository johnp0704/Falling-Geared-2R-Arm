# ME5250 Project 2, Option 2: falling 2R arm with geared motors

### How to run
```
pip install -r requirements.txt
python project2.py
```
This prints the D1, D3, D4, D5 and D6 values and saves the following plots into this folder.

| Plot | What it shows |
|---|---|
| `D3_case_a.png`, `D3_case_b.png`, `D3_case_c.png` | $\theta$, $\dot\theta$, $\ddot\theta$ and the motor currents for each case |
| `D4_residuals.png` | the residual $M\ddot\theta + c + g - \tau_{motor}$ on the MuJoCo data |
| `D5_energy.png` | the energy balance $\Delta E + \int i^2R\,dt = \int Vi\,dt$ |
| `D6_gear_ratio.png` | case (b) at $G$ = 10, 50 and 100 |

### Model
The arm moves in the x-z plane. $\theta$ is measured CCW from $+x$. Gravity is $-z$.

Each link is a `cylinder` geom 1 m long with `mass="1"`, so the density is constant and MuJoCo computes the inertia. Each joint has armature $= G^2 I_{rotor}$. The motors are `<motor gear="G">`, with ctrl $= k_t i$. The control callback sets $i = (V - k_b G\dot\theta)/R$.

### D2 equations used in the code
The rotor of motor 1 spins at $G\dot\theta_1$. Motor 2 rides on link 1, so its rotor spins at $\dot\theta_1 + G\dot\theta_2$. The equations of motion are

$$M(\theta)\ddot\theta + c(\theta,\dot\theta) + g(\theta) = G k_t i$$

$$M = \begin{bmatrix} 2I_c + m\ell^2 + m(L^2+\ell^2+2L\ell c_2) & I_c + m(\ell^2+L\ell c_2)\\ I_c + m(\ell^2+L\ell c_2) & I_c+m\ell^2\end{bmatrix}
+ \underbrace{G^2I_r\begin{bmatrix}1&0\\0&1\end{bmatrix}}_{\text{armature}}
+ \underbrace{I_r\begin{bmatrix}1&G\\G&0\end{bmatrix}}_{\text{neglected by armature}}$$

where $\ell = L/2$ and $I_c = m(L^2/12 + r^2/4)$. The terms $c$ and $g$ are the same as for the arm without motors, because the rotor terms are constant and the rotor masses are ignored.
