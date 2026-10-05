# Optical Flow Formulations: Sparse Lucas-Kanade vs. Dense Farneback

Optical flow estimates apparent 2D velocity fields $\mathbf{v} = (u, v)^T$ across consecutive image frames $I(\mathbf{x}, t)$ and $I(\mathbf{x} + \mathbf{v}, t + \Delta t)$.

---

## 1. The Brightness Constancy Assumption

Under small displacements and constant scene illumination:
$$
I(x, y, t) = I(x + \Delta x, y + \Delta y, t + \Delta t)
$$
First-order Taylor expansion yields the **Optical Flow Constraint Equation (OFCE)**:
$$
\nabla I \cdot \mathbf{v} + \frac{\partial I}{\partial t} = I_x u + I_y v + I_t = 0
$$
Because this single scalar equation has two unknowns $(u, v)$, additional spatial constraints are required to overcome the **Aperture Problem**.

---

## 2. Sparse Pyramidal Lucas-Kanade with Forward-Backward Consistency

Lucas-Kanade assumes velocity $\mathbf{v} = (u, v)$ is constant across a local spatial neighborhood $\Omega$ of size $W \times W$ (e.g. $21 \times 21$ pixels):

$$
\min_{u, v} \sum_{\mathbf{x} \in \Omega} \left( I_x(\mathbf{x}) u + I_y(\mathbf{x}) v + I_t(\mathbf{x}) \right)^2
$$
Setting derivatives to zero gives the normal equations:
$$
\begin{bmatrix}
\sum I_x^2 & \sum I_x I_y \\
\sum I_x I_y & \sum I_y^2
\end{bmatrix}
\begin{bmatrix} u \\ v \end{bmatrix}
= - \begin{bmatrix} \sum I_x I_t \\ \sum I_y I_t \end{bmatrix}
$$
The coefficient matrix $G = \mathbf{A}^T \mathbf{A}$ is the structure tensor (second moment matrix).
Corners detected via the Shi-Tomasi criterion ($\min(\lambda_1, \lambda_2) > \lambda_{\text{min}}$) ensure $G$ is well-conditioned and invertible.

### Multi-Scale Pyramid:
To resolve large displacements without violating first-order Taylor approximations, frames are recursively downsampled into a Gaussian pyramid $L = 0, \dots, L_{\max}$. Coarse flow estimates at level $L+1$ are propagated as initial guesses to level $L$.

### Forward-Backward Consistency Error Pruning:
For feature point $\mathbf{p}_t$:
1. Forward tracking: $\mathbf{p}_{t+1} = \text{Track}(\mathbf{p}_t, I_t, I_{t+1})$.
2. Backward tracking: $\hat{\mathbf{p}}_t = \text{Track}(\mathbf{p}_{t+1}, I_{t+1}, I_t)$.
3. Consistency error:
$$
e_{\text{FB}} = \|\mathbf{p}_t - \hat{\mathbf{p}}_t\|_2
$$
Tracks with $e_{\text{FB}} > 1.0$ pixel or out-of-bounds statuses are pruned.

---

## 3. Dense Gunnar Farneback Flow

Farneback's method approximates local image intensity neighborhoods at each pixel by quadratic polynomials:
$$
f_1(\mathbf{x}) \approx \mathbf{x}^T \mathbf{A}_1 \mathbf{x} + \mathbf{b}_1^T \mathbf{x} + c_1
$$
$$
f_2(\mathbf{x}) = f_1(\mathbf{x} - \mathbf{d}) \approx \mathbf{x}^T \mathbf{A}_2 \mathbf{x} + \mathbf{b}_2^T \mathbf{x} + c_2
$$
Equating coefficients yields:
$$
\mathbf{A}_2 = \mathbf{A}_1 = \mathbf{A}(\mathbf{x})
$$
$$
\mathbf{b}_2 - \mathbf{b}_1 = -2 \mathbf{A}(\mathbf{x}) \mathbf{d}
$$
Solving for displacement $\mathbf{d}$:
$$
2 \mathbf{A}(\mathbf{x}) \mathbf{d} = -(\mathbf{b}_2 - \mathbf{b}_1)
$$
Regularized weighted spatial integration over a neighborhood $w(\Delta \mathbf{x})$ produces a smooth, continuous velocity field $(u, v)$ across all image pixels.
