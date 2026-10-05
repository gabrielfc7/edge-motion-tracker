# Edge Latency Profiling & Algorithmic Trade-offs

Deploying real-time motion tracking onto embedded edge processors (e.g. Raspberry Pi, Jetson Nano, Apple Silicon, embedded clinical scanners) requires balancing latency against spatial resolution and tracking density.

---

## 1. Algorithmic Computational Complexity

| Characteristic | Sparse Pyramidal Lucas-Kanade | Dense Gunnar Farneback |
|---|---|---|
| **Complexity** | $\mathcal{O}(K \cdot W^2 \cdot L)$ where $K = \text{point count}$ | $\mathcal{O}(H \cdot W \cdot L \cdot \text{poly\_n}^2)$ |
| **Output** | Trajectories of $K$ discrete points | Full vector field $(u, v)$ for all $H \times W$ pixels |
| **Typical Latency ($256\times 256$)** | **$< 1.5$ ms** ($> 600$ FPS) | **$\approx 8 - 15$ ms** ($70 - 120$ FPS) |
| **Forward-Backward Check** | Built-in ($e_{\text{FB}} \le 1.0$ px) | None (inherently dense interpolation) |
| **Best Used For** | Boundary tracking, strain gauges, real-time edge embedded | Full-field fluid flow, dense strain tensor heatmaps |

---

## 2. Profiling Methodology

All benchmarks measure:
1. **Warmup Cycles ($N_{\text{warmup}} \ge 3$):** Cache warming and JIT optimization.
2. **Precision High-Resolution Monotonic Timers:** `time.perf_counter()`.
3. **Statistical Distribution Metrics:**
   - Mean Latency (ms)
   - Median Latency (ms)
   - 95th Percentile Latency (ms) — captures tail latency spikes.
   - Effective Throughput (Frames Per Second - FPS).
