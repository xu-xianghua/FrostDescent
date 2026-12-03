# Mathematical Formulation & Numerical Algorithm

This document details the mesoscale governing equations, structured prismatic finite-volume discretization, semi-implicit coupling, fused CUDA kernels, and memory budget implemented in **FrostDescent v1.0.0-rc1**.

---

## 1. Governing Equations

Within a 3D domain $[0, L_x] \times [0, L_y] \times [0, L_z]$ above an impermeable cold wall at $z = 0$ ($T = T_w$ or $T = T_w(x, y)$), FrostDescent evolves temperature $T(\mathbf{x}, t)$, water-vapor density $\rho_v(\mathbf{x}, t)$, and local ice volume fraction $\phi(\mathbf{x}, t) \in [0, 1]$:

$$(\rho c_p)_{\text{eff}} \frac{\partial T}{\partial t} = \nabla \cdot \left( k_{\text{eff}} \nabla T \right) + \dot{m}''' L_{\text{subl}}$$

$$\frac{\partial (\theta \rho_v)}{\partial t} = \nabla \cdot \left( D_{\text{eff}} \nabla \rho_v \right) - \dot{m}'''$$

$$\rho_{\text{ice}} \frac{\partial \phi}{\partial t} = \dot{m}'''$$

where $(\rho c_p)_{\text{eff}} = \phi \rho_{\text{ice}} c_{p,\text{ice}} + (1 - \phi) \rho_{\text{gas}} c_{p,\text{gas}}$. The vapor storage factor $\theta$ is configurable via `vapor_storage_mode`: `apparent` ($\theta = 1$, default) or `porous` ($\theta = \max(1-\phi, 10^{-6})$); verified to differ by `< 10⁻⁴` in frost mass due to $\rho_v / \rho_{\text{ice}} \sim 10^{-6}$.

### Built-in Physical Closures
- **Thermal conductivity (`conductivity.py`)**: `vrh` (Voigt–Reuss–Hill average, default), `maxwell`, `emt` (Bruggeman symmetric), `lee1994`, and `linear`.
- **Vapor diffusivity (`diffusivity.py`)**: `bruggeman` ($D_{\text{eff}} = D_v \max((1-\phi)^{1.5}, 10^{-4})$, default) and `linear`.
- **Phase-change kinetics (`kinetics.py`)**: Hertz–Knudsen $\dot{m}''' = \alpha \sqrt{R_v T / (2\pi)}\, a_{iv}\, (\rho_v - \rho_{\text{sat}}(T))$ with configurable $a_{iv}$ (`legacy_cell`: $V_i^{-1/3}$ or `fixed_length`: $1/\ell_c$), plus a `0 °C` deposition cutoff (`max_deposition_temperature = 273.15 K`).
- **Front-advancement mask (`front.py`)**: Mixed cells ($\epsilon_\phi < \phi < 1-\epsilon_\phi$) remain continuously active; pure-gas cells ($\phi \le \epsilon_\phi$) activate when at least one direct neighbor satisfies $\phi \ge \phi_{\text{crit}}$. Built-in modes: `hermes` (default, $\rho_{\text{crit}} = \text{clip}[207\exp(0.266\,T_{i,^\circ\text{C}} - 0.0615\,T_{w,^\circ\text{C}}), 25, 400]\ \text{kg/m}^3$), `hermes_surface`, `hayashi`, and `constant`.
- **Reduced-order external boundary layer (`boundary.py`)**: Chilton–Colburn mass transfer $h_m = h_{\text{conv}}/(\rho_{\text{gas}} c_{p,\text{gas}} \text{Le}^{2/3})$ with three resistance modes: `compensated` (global headspace $z > h_{\max}$), `compensated_local` (column-wise $z > h_{\text{local}}(x, y)$), and `series` (uncompensated Robin).

---

## 2. Regular-Polygon Prismatic Finite-Volume Discretization

All three regular planar tilings map onto contiguous 3D arrays `(nz, ny, nx)`:

| Grid Type | Lateral Neighbors | Geometric Factor $g_{ij} = A_{ij}/d_{ij}$ | Planar Operator Order (`V01`) |
|---|---:|---|---|
| `cartesian` | 4 | $g_x = \Delta y\Delta z/\Delta x,\; g_y = \Delta x\Delta z/\Delta y$ | 2nd order (anisotropic leading error) |
| **`hex_prism` (`odd-r`)** | **6** | **$g_{\text{hex}} = \Delta z / \sqrt{3}$ (all 6 faces equal)** | **2nd order (rotationally isotropic leading error)** |
| `tri_prism` | 3 | $g_{\text{tri}} = \sqrt{3}\,\Delta z$ | 1st order pointwise (non-centrosymmetric) |

Face conductances use harmonic averaging $a_{ij} = g_{ij} \frac{2\Gamma_i\Gamma_j}{\max(\Gamma_i+\Gamma_j, 10^{-30})}$, yielding symmetric positive-definite (SPD) linear systems for both diffusion and heat conduction.

---

## 3. Semi-Implicit Time-Stepping & Conservation

Each time step $\Delta t$ executes:
1. **Headspace evaluation**: Compute $(L_{\text{gap}}, \text{headspace\_mask})$ from $\phi^n$.
2. **Front mask & kinetics**: Evaluate `interface_mask` from $(\phi^n, T^n)$ and linear coefficient $c_i \ge 0$.
3. **Implicit vapor diffusion solve**: Assemble $D_{\text{eff}}(\phi^n)$ conductances, add implicit diagonal sink $V_i c_i$ and storage $V_i \theta/\Delta t$, and solve for $\rho_v^{n+1}$ via PCG. Setting `exact_active_set=True` enables active-set re-solving on sublimation/clamping cells for `< 10⁻⁷–10⁻¹²` closed-domain mass conservation.
4. **Consistent clipped phase source**: Compute $\dot{m}_i$ clipped to $[-\phi_i, 1-\phi_i] V_i \rho_{\text{ice}}/\Delta t$; use the identical $\dot{m}_i$ for both $S_{T,i} = \dot{m}_i L_{\text{subl}}$ and $\Delta\phi_i = \dot{m}_i \Delta t / (V_i \rho_{\text{ice}})$.
5. **Latent-damped implicit heat solve**: Add diagonal damping $d_{T,i} = L_{\text{subl}} G_{\text{eff},i} (\partial \rho_{\text{sat}}/\partial T)_{T_i^n}$ with $G_{\text{eff},i} = \frac{V_i c_i G_{\text{supply},i}}{V_i c_i + G_{\text{supply},i}}$ to both sides of the energy equation and solve for $T^{n+1}$.
6. **Phase update & budget**: Set $\phi^{n+1} = \text{clip}(\phi^n + \Delta\phi, 0, 1)$ and update open-domain mass/heat flux integrals.

---

## 4. Matrix-Free Fused CUDA Kernels & Memory Budget

`frostdescent/kernels.py` implements four FP64 `cp.RawKernel` routines (`apply_stencil_3d`, `apply_stencil_hex_3d`, `pcg_update_xrz`, `pcg_update_p`), reducing kernel launches per PCG iteration from `~18` to `5` and checking residual convergence every `pcg_check_every = 10` iterations.

Peak FP64 memory for `hex_prism` is **`180 B/cell`** theoretical live arrays (`215 B/cell` CuPy reserved, **`20.07 GiB`** for `100,082,500` cells on an RTX 4090), compared to `> 350 B/cell` peak during explicit CSR assembly.
