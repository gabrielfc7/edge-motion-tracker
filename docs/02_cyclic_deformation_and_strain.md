# Cyclic Deformation Mechanics, Strain Tensors & Harmonic Analysis

In cardiovascular imaging (echocardiography speckle tracking) and mechanical structural health monitoring, displacement fields $\mathbf{u}(\mathbf{x}, t) = (u, v)^T$ are converted into physical strain tensors and frequency spectra.

---

## 1. 2D Infinitesimal Strain Tensor

From spatial displacement gradients:
$$
\boldsymbol{\varepsilon} = \begin{bmatrix}
\varepsilon_{xx} & \varepsilon_{xy} \\
\varepsilon_{xy} & \varepsilon_{yy}
\end{bmatrix}
= \begin{bmatrix}
\frac{\partial u}{\partial x} & \frac{1}{2}\left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right) \\
\frac{1}{2}\left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right) & \frac{\partial v}{\partial y}
\end{bmatrix}
$$

### Principal Strains (Eigenvalues):
$$
\varepsilon_{1, 2} = \frac{\varepsilon_{xx} + \varepsilon_{yy}}{2} \pm \sqrt{\left(\frac{\varepsilon_{xx} - \varepsilon_{yy}}{2}\right)^2 + \varepsilon_{xy}^2}
$$
### Maximum In-Plane Shear Strain:
$$
\gamma_{\max} = \varepsilon_1 - \varepsilon_2 = 2 \sqrt{\left(\frac{\varepsilon_{xx} - \varepsilon_{yy}}{2}\right)^2 + \varepsilon_{xy}^2}
$$

---

## 2. Radial & Circumferential Strain for Circular / Cardiac Geometries

For tracked boundary point clouds $\mathbf{p}_i(t) = (x_i(t), y_i(t))$ relative to center $\mathbf{c} = (x_c, y_c)$:

### Mean Cavity Radius:
$$
\bar{R}(t) = \frac{1}{N}\sum_{i=1}^N \|\mathbf{p}_i(t) - \mathbf{c}\|_2
$$

### Fractional Radial Strain:
$$
\varepsilon_r(t) = \frac{\bar{R}(t) - \bar{R}_0}{\bar{R}_0}
$$
- $\varepsilon_r(t) > 0$: Expansion (diastole / dilation).
- $\varepsilon_r(t) < 0$: Contraction (systole / compression).

---

## 3. Harmonic Fourier Spectral Decomposition

Given sampled deformation signal $s(t)$ at frame rate $f_s$:
$$
S(f) = \sum_{n=0}^{N-1} s(t_n) e^{-j 2\pi f t_n}
$$

### Dominant Cyclic Frequency:
$$
f_{\text{dominant}} = \arg\max_{f \in [f_{\min}, f_{\max}]} |S(f)|^2
$$

### Rate Conversion:
$$
\text{BPM / RPM} = 60 \cdot f_{\text{dominant}}
$$
Peak-to-peak amplitude is estimated directly from detrended temporal extrema:
$$
A_{\text{peak}} = \frac{\max(s) - \min(s)}{2}
$$
