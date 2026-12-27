# Quantum-VYVANSE

**Extended-release GPU acceleration and magnetic-anisotropy extensions for Quantum ESPRESSO.**

[![License: GPL v2+](https://img.shields.io/badge/License-GPL%20v2%2B-blue.svg)](./LICENSE)

**Quantum-VYVANSE** is a `GPL-2.0-or-later` GPU-accelerated extension of [Quantum ESPRESSO](https://www.quantum-espresso.org) built on top of [Discovered Materials' `dm_qe`](https://github.com/discovered-materials/dm_qe) (`459623780`). It combines a full-stack CUDA/OpenACC acceleration engine for `pw.x` (noncollinear+SOC, collinear, and hybrid functionals) and `ph.x` with three magnetic-materials extensions:

1. **Smooth Variational Multicollinear PBE (`MC-PBE`)** with an exact dual-jet CUDA linear-response kernel.
2. **Single-Orientation Self-Consistent K<sub>1</sub> DFPT** with exact atomic site decomposition (K<sub>1</sub> = ∑<sub>I</sub> K<sub>1,I</sub>).
3. **Spherical Open-Core 4f + Rank-14 Pauli Orthogonalization Shift** inside `pw.x`, coupled to a **14-spin-orbital 4f<sup>n</sup> multiplet CI** companion solver (combining DFT crystal/exchange fields with tabulated free-ion Slater/SOC parameters and empirical T<sub>C</sub> / m<sub>3d</sub>(T) curves) for rare-earth permanent magnets (SmCo<sub>5</sub>, 68-atom Nd<sub>2</sub>Fe<sub>14</sub>B).

Across the 9 noncollinear+SOC SCF benchmarks and all converged noncollinear+SOC hybrid benchmarks, Quantum-VYVANSE matches unmodified upstream Quantum ESPRESSO 7.6 GPU to `|ΔE| ≤ 3×10⁻⁸ Ry` (`0.00e+00 Ry` on converged `HSE06+SOC`) and reduces peak VRAM on the 64-atom Fe supercell.

---

## Benchmarks vs. Upstream Quantum ESPRESSO 7.6 GPU

All benchmarks below were collected on an idle **NVIDIA H100 NVL (94 GiB)** using NVIDIA HPC SDK 25.5 / CUDA 12.9 (`--with-cuda-cc=90`) and single MPI rank (`-np 1`) with default runtime settings, unless explicitly noted as CUDA MPS (`-np N -nk N`). Input decks, pseudopotentials, cutoffs (`ecutwfc`), k-meshes, and convergence thresholds (`conv_thr`) are bit-for-bit identical across builds. Full machine-readable JSON receipts are archived in [`results/`](./results/).

> **Methodology & provenance notes:**
> - **Thread counts (`--omp 1` vs. `--omp 4`):** All Quantum-VYVANSE runs and the unmodified `dm_qe@459623780` controls (`results/dm_qe_{core,large}.json`) ran with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The original pinned `upstream_oracle_{core,large}.json` receipts were recorded with `--omp 4` (the prior `qe_verifier.py` default). Because unmodified `dm_qe` leaves noncollinear PBE `pw.x` untouched, `results/dm_qe_{core,large}.json` provides a direct `--omp 1` baseline across all 9 cases: every wall time matches `upstream_oracle` (`--omp 4`) within `−3.0%` to `+2.6%` (`8.86×` geomean vs. `dm_qe` at `--omp 1`, vs. `8.84×` vs. `upstream_oracle` at `--omp 4`).
> - **Forces & stress:** All archived SCF benchmark decks set `tprnfor = .false., tstress = .false.`. While the patch guards `lforce`/`tstress` (automatically disabling `QE_GPU_TILED_VKB` and flushing the GPU `evc` cache before post-SCF evaluation), force and stress parity have not yet been archived in `results/`—verify forces/stress against stock QE on your target system before production relaxations or MD.
> - **Build provenance:** The headline noncollinear+SOC SCF (`vyvanse_soc_{core,large}.json`), EXX (`vyvanse_nc_exx_soc.json`, `vyvanse_hybrids_and_ph.json`), `MC-PBE`, core `K₁`, and `SmCo₅` receipts ran on the unified `dm_qe` build (`/opt/qe-unified/bin/pw.x`). The optional MPS scaling runs (`vyvanse_soc_mps*.json`), `vyvanse_feature2_k1_prod.json`, and `vyvanse_feature3_nd2fe14b.json` were archived from the standalone `--qe76` build (`/opt/qe-work/bin/pw.x`).

### 1. Noncollinear + Spin-Orbit Coupling (`pw.x` SCF, `-np 1`)

| Benchmark | Atoms / k-mesh / `nbnd` | Upstream QE 7.6 (`--omp 4`) | Unmodified `dm_qe` (`--omp 1`) | Quantum-VYVANSE (`--omp 1`) | Speedup (vs. Up / vs. `dm_qe`) | \|ΔE\| (Ry) | Peak VRAM (Up → VYVANSE) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12` (**m** ∥ c) | 2 at, 12×12×8, 48 | 43.19 s (12 it) | 42.59 s (12 it) | **4.90 s** (10 it) | **8.82×** / 8.70× | `0.0e+00` | 1,987 → 3,365 MiB |
| `hcp_co_12` (**m** ∥ a) | 2 at, 12×12×8, 48 | 95.92 s (12 it) | 97.17 s (12 it) | **6.38 s** (10 it) | **15.03×** / 15.23× | `0.0e+00` | 1,989 → 3,791 MiB |
| `yco5_6` (**m** ∥ c) | 6 at, 6×6×6, 128 | 63.64 s (21 it) | 64.97 s (21 it) | **9.04 s** (16 it) | **7.04×** / 7.19× | `0.0e+00` | 2,407 → 5,411 MiB |
| `yco5_6` (**m** ∥ a) | 6 at, 6×6×6, 128 | 123.86 s (23 it) | 127.57 s (23 it) | **12.32 s** (17 it) | **10.05×** / 10.35× | `0.0e+00` | 2,409 → 6,427 MiB |
| `yfe11ti_2` (**m** ∥ c) | 13 at, 2×2×2, 256 | 77.49 s (46 it) | 75.50 s (46 it) | **11.84 s** (21 it) | **6.54×** / 6.38× | `3.0e-08` | 3,133 → 6,313 MiB |
| `yco5_10` (**m** ∥ c) | 6 at, 10×10×8, 128 | 150.75 s (19 it) | 148.89 s (19 it) | **15.04 s** (17 it) | **10.02×** / 9.90× | `1.0e-08` | 2,413 → 7,259 MiB |
| `yfe11ti_4` (**m** ∥ c) | 13 at, 4×4×4, 256 | 387.24 s (48 it) | 388.68 s (48 it) | **25.49 s** (20 it) | **15.19×** / 15.25× | `0.0e+00` | 3,249 → 9,283 MiB |
| `fe32_soc` (**m** ∥ z) | 32 at, 2×2×1, 600 | 99.09 s (32 it) | 100.28 s (32 it) | **17.32 s** (14 it) | **5.72×** / 5.79× | `3.0e-08` | 7,067 → 9,675 MiB |
| `fe64_soc` (**m** ∥ z)\* | 64 at, 1×1×2, 1152 | 499.31 s (45 it) | 498.52 s (45 it) | **81.36 s** (15 it) | **6.14×** / 6.13× | `2.0e-08` | **21,413 → 21,179 MiB (−234 MiB)** |
| **9-Case Summary** | **Aggregate / Geo Mean** | **1,540.49 s** | **1,544.15 s** | **183.69 s** | **8.84× / 8.86× geomean** | **ΔMAE = 0.0000 meV** | Receipts: [`vyvanse_soc_{core,large}.json`](./results/), [`dm_qe_{core,large}.json`](./results/) |

*\*In the archived `results/vyvanse_soc_large.json`, `fe64_soc` has `"PASS": false` solely because QE prints `absolute magnetization` in `F8.2` format (`0.01 μ_B` resolution) and rounded `167.27` vs. `167.26 μ_B` (1 ULP), tripping the verifier's old `5.0e-3` check while `|ΔE| = 2.0e-8 Ry` (`0.004 μeV/atom`) and `|ΔM_tot| = 0.00 μ_B`. `benchmarks/qe_verifier.py` now uses a `1.1e-2 μ_B` tolerance matching QE's `F8.2` printout quantization.*

<details>
<summary><strong>Optional CUDA MPS Multi-Pool Scaling (<code>-np N -nk N</code> on single H100 vs. single-rank Upstream QE 7.6)</strong></summary>

| Benchmark | MPS Ranks (`-nk`) | Upstream QE 7.6 (`-np 1`) | Quantum-VYVANSE (MPS) | Speedup | \|ΔE\| (Ry) | Peak VRAM |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12/z` | 4 | 43.19 s | 5.42 s (10 it) | **7.97×** | `0.0e+00` | 8,262 MiB |
| `hcp_co_12/a90` | 4 | 95.92 s | 6.54 s (10 it) | **14.66×** | `0.0e+00` | 8,750 MiB |
| `yco5_6/z` | 4 | 63.64 s | 9.16 s (17 it) | **6.95×** | `0.0e+00` | 10,532 MiB |
| `yco5_6/a90` | 4 | 123.86 s | 11.81 s (18 it) | **10.49×** | `0.0e+00` | 11,398 MiB |
| `yfe11ti_2/z` | 2 | 77.49 s | **10.28 s** (20 it) | **7.54×** | `0.0e+00` | 7,592 MiB |
| `yco5_10/z` | 8 | 150.75 s | 15.29 s (17 it) | **9.86×** | `1.0e-08` | 21,324 MiB |
| `yfe11ti_4/z` | 4 | 387.24 s | **24.05 s** (20 it) | **16.10×** | `0.0e+00` | 17,096 MiB |
| `fe32_soc/z` | 3 | 99.09 s | 18.23 s (14 it) | **5.44×** | `9.0e-08` | 23,711 MiB |

</details>

### 2. Noncollinear + Spin-Orbit Hybrid Functionals (`HSE06 + SOC`, `-np 1 --omp 1`)

In upstream QE 7.6, `noncolin = .true.` forces `exxinit` onto the host CPU and disables batched GPU pair-density evaluation. Quantum-VYVANSE implements a full GPU-resident spinor `exxinit` and batched spinor `vexx_fast_main_nc_{dp,sp}` kernel (supporting both time-reversal symmetric and ferromagnetic `domag = .true.` systems):

| Benchmark (`HSE06 + SOC`) | Upstream QE 7.6 Wall | Quantum-VYVANSE Wall (FP64 / `SP=1`) | Wall Speedup | PWSCF Speedup | `exxinit` (Up → VYV) | \|ΔE\| (Ry) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Si` (4<sup>3</sup> k, 2<sup>3</sup> q, 50 Ry) | 51.17 s | **4.36 s** / 4.41 s | **11.7×** | **14.7×** | 45.68 s → 0.15 s (305×) | `0.00e+00` |
| `Si` (6<sup>3</sup> k, 2<sup>3</sup> q, 50 Ry) | 243.52 s | **5.12 s** / 5.22 s | **47.6×** | **58.3×** | 231.12 s → 0.18 s (1,284×) | `0.00e+00` |
| `fcc-Au` 5d (4<sup>3</sup> k, 2<sup>3</sup> q, 60 Ry) | 222.07 s | 7.09 s / **7.04 s** | **31.3×** (31.5×) | **36.2×** | 210.12 s → 0.14 s (1,501×) | `0.00e+00` |
| Monolayer MoS<sub>2</sub> (6×6×1 k, 50 Ry) | >360.0 s (timeout) | 15.63 s / **14.97 s** | **>23.0×** (>24.1×) | **>24.6×** | → 0.36 s | Converged (`-182.96217041 Ry`) |
| Ferromagnetic `hcp-Co` (`domag`, 4×4×2 k) | >360.0 s (timeout) | 17.69 s / **17.45 s** | **>20.4×** (>20.6×) | **>21.5×** | → 0.86 s | Exact M = [0, 0, 3.37] / 4.08 μ<sub>B</sub> |
| Ferromagnetic `hcp-Co` (`domag`, 2×2×1 k, 1<sup>3</sup> q) | 14.41 s | **5.58 s** | **2.58×** | **2.89×** | 5.97 s → 0.14 s (43×) | `0.00e+00` (exact M = 3.00 / 3.81 μ<sub>B</sub>) |

Receipt: [`results/vyvanse_nc_exx_soc.json`](./results/vyvanse_nc_exx_soc.json).

### 3. Collinear Hybrid Functionals (`HSE06`), Collinear PBE, & Phonon DFPT (`ph.x`, `-np 1 --omp 1`)

Built on Discovered Materials' `dm_qe` GPU `ph.x` and batched collinear `EXX` engines unified with Quantum-VYVANSE's core `pw.x` SCF accelerators:

| Benchmark | Upstream QE 7.6 Wall | Quantum-VYVANSE Wall | Wall Speedup | Internal `PWSCF`/`PH` Speedup | Notes / Parity |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Si` USPP `HSE06` (6<sup>3</sup> k, 2<sup>3</sup> q, 35 Ry) | 85.29 s | **4.30 s** | **19.9×** | **25.1×** | \|ΔE\| = `0.00e+00 Ry` (`-21.23690794 Ry`) |
| Si<sub>8</sub> USPP `HSE06` (8-at, 4<sup>3</sup> k, 2<sup>3</sup> q, 35 Ry) | >600.0 s (EXX it 1) | **21.00 s** | **>28.6×** | **>30×** | Converged (`-85.02823879 Ry`) |
| `Si` NC `HSE06` (10<sup>3</sup> k, 2<sup>3</sup> q, 60 Ry) | 25.33 s | **5.87 s** | **4.31×** | **4.89×** | Matches `dm_qe` to `0.00e+00 Ry`\* |
| Monolayer MoS<sub>2</sub> `HSE06` (6×6×1 k, 2×2×1 q) | 15.23 s | **6.57 s** | **2.32×** | **2.53×** | Matches `dm_qe` to `0.00e+00 Ry`\* |
| Collinear Fe<sub>16</sub> PBE (`nspin=2`, 4<sup>3</sup> k, 80 Ry) | 39.41 s (27 it) | **14.49 s** (15 it) | **2.72×** | **2.83×** | Matches `dm_qe` to `0.00e+00 Ry`\* |
| `Si` `ph.x` at Γ (`epsil = .true.`) | 11.00 s | **3.34 s** | **3.29×** | **4.19×** (`PH`) | ε<sub>∞</sub> = 24.8327, ω<sub>TO</sub> = 519.31 cm<sup>−1</sup> |
| `Si` `ph.x` at q = (0.3, 0.2, 0.1) | 59.87 s | **4.91 s** | **12.2×** | **14.9×** (`PH`) | Max \|Δω\| < 0.03 cm<sup>−1</sup> across all 6 modes |

*\*All three rows match unmodified `dm_qe@459623780` to `0.00e+00 Ry` (archived side-by-side in [`results/vyvanse_hybrids_and_ph.json`](./results/vyvanse_hybrids_and_ph.json)), and the standalone `--qe76` build (`vyvanse_qe76`) matches pinned `qe-7.6` to `0.00e+00 Ry` (`Si` NC `HSE06`: `-16.67335951 Ry`; `Fe₁₆` PBE: `-4010.20121445 Ry` in `13.55 s`). Note that unmodified `dm_qe@459623780` itself differs from `qe-7.6` by `+3.5e-5 Ry` on `Si` NC `HSE06`, `+0.0140 Ry` on `MoS₂` collinear `HSE06`, and `−0.0647 Ry` (`~55 meV/atom`) on collinear `nspin=2` `Fe₁₆` PBE using the fully-relativistic `Fe.upf`. Because we have not isolated the upstream `q-e@develop`/`dm_qe` commit behind that `0.0647 Ry` collinear FR-pseudo shift, use `--qe76` (or verify against your reference build) if you require exact `qe-7.6` parity on collinear PBE with FR pseudopotentials.*

---

## New Magnetic-Materials Physics Features

Quantum-VYVANSE introduces three tightly integrated capabilities inside `pw.x` (plus one standalone companion Python CI solver) for magnetocrystalline anisotropy and rare-earth permanent-magnet modeling.

### Feature 1: Smooth Variational Multicollinear PBE (`MC-PBE`) + Exact Dual-Jet Kernel

**Motivation.** Upstream Quantum ESPRESSO's noncollinear PBE functional projects gradients onto the local magnetization unit vector <b>m̂</b>(<b>r</b>) = <b>m</b>(<b>r</b>) / |<b>m</b>(<b>r</b>)|, introducing a non-analytic cusp wherever |<b>m</b>(<b>r</b>)| → 0 (interstitial regions, nodal planes, non-magnetic atoms). While benign in many static total-energy runs, that cusp causes severe numerical instabilities in noncollinear linear response (d<b>V</b><sub>xc</sub>/d<b>m</b>).

**Implementation (`UtilXlib/qe_mc_pbe.cu`).** Quantum-VYVANSE adds a smooth, variationally consistent multicollinear PBE functional constructed by averaging collinear PBE over an isotropic spherical quadrature of N<sub>Ω</sub> spin projection axes <b>û</b><sub>q</sub> (`mc_xc_order`, default `12`):

```math
E_{\text{xc}}^{\text{MC-PBE}}[n, \mathbf{m}] = \int d\mathbf{r}\, \sum_{q=1}^{N_\Omega} w_q\, \varepsilon_{\text{xc}}^{\text{PBE}}\!\left(n_q^+, n_q^-, |\nabla n_q^+|, |\nabla n_q^-|\right), \qquad n_q^\pm = \frac{1}{2}\!\left(n \pm \hat{\mathbf{u}}_q \cdot \mathbf{m}\right).
```

Because every quadrature term is smooth through <b>m</b> = <b>0</b> and invariant under global spin rotations, the functional has an analytic, symmetric second derivative everywhere. `qe_mc_pbe.cu` evaluates both the potential (v<sub>0</sub>, <b>B</b><sub>xc</sub>) and the exact linear-response kernel (dV<sub>xc</sub>/dn, dV<sub>xc</sub>/d<b>m</b>) on GPU via exact dual-jet differentiation, plugged directly into `PW/src/v_of_rho.f90` and `LR_Modules/dv_of_drho.f90`.

**Usage in `pw.x` (`&SYSTEM`):**
```fortran
&SYSTEM
  noncolin    = .true.
  lspinorb    = .true.
  mc_pbe      = .true.
  mc_xc_order = 12        ! spherical quadrature order (default: 12)
/
```

**H100 Verification ([`results/vyvanse_feature1_mcpbe.json`](./results/vyvanse_feature1_mcpbe.json)):**
- GPU vs. host reference parity: **`4.44 × 10⁻¹⁶`**
- Analytical Hessian symmetry relative error: **`4.41 × 10⁻¹⁵`**
- Finite-difference verification: gradient **`2.09 × 10⁻⁹`**, scalar/magnetic kernel **`1.57 × 10⁻⁹`** / **`1.27 × 10⁻¹¹`**, `n_clamped = 0`
- End-to-end `SO(3)` spin-rotation invariance on non-SOC `hcp-Co` (`0°` vs. `37°`): **`0.0000 μeV`** (`-612.06789233 Ry` identical to all printed digits)

---

### Feature 2: Single-Orientation Self-Consistent K<sub>1</sub> DFPT + Exact Atomic Site Decomposition

**Motivation.** Computing the uniaxial magnetocrystalline anisotropy constant K<sub>1</sub> by subtracting two total-energy SCF runs (ΔE = E[<b>m</b> ∥ a] − E[<b>m</b> ∥ c]) requires resolving sub-meV differences out of 10<sup>4</sup>–10<sup>5</sup> eV total energies, amplifies k-mesh and symmetry-breaking noise, doubles the required SCF work, and gives no direct way to decompose K<sub>1</sub> onto individual crystallographic sites.

**Implementation (`PW/src/qe_k1_dfpt.f90`).** Enabled via `l_k1_dfpt = .true.` (paired with `mc_pbe = .true.`), Quantum-VYVANSE runs **one** ground-state SCF calculation along the reference axis (e.g., <b>ẑ</b>) and immediately performs a self-consistent spin-co-moving unitary rotation perturbation U(θ) = exp(−i (θ/2) <b>n̂</b><sub>rot</sub> · <b>σ</b>).

1. In the co-moving frame, the perturbation enters strictly through the spin-orbit coupling commutators H<sup>(1)</sup><sub>SOC</sub> and H<sup>(2)</sup><sub>SOC</sub> on the nonlocal pseudopotential projectors, while a global transverse Lagrange multiplier <b>λ</b><sup>(1)</sup> · <b>σ</b> enforces zero net transverse moment drift (<b>M</b><sub>1</sub><sup>⊥</sup> = <b>0</b>).
2. Self-consistent charge/spin response is converged via a GPU-resident **coarse-k TF32 inner-GMRES preconditioned FGMRES** outer loop (`QE_GPU_K1_STONER=2`, default) wrapping a zero-sync device **Sternheimer CG** solver (with opt-in conduction-subspace deflation via `QE_GPU_K1_DEFLATE=1`).
3. At convergence, `pw.x` reports three consistency checks on K<sub>1</sub> — Hellmann–Feynman (K<sub>1</sub><sup>HF</sup>), variational second-order (K<sub>1</sub><sup>Var</sup>), and the Ward-identity torque form (K<sub>1</sub><sup>Ward</sup> = −½ <b>λ</b><sup>(1)</sup> · (<b>n̂</b> × <b>M</b><sub>0</sub>)) — along with an **exact additive atomic site decomposition**:

   ```math
   K_1 = \sum_{I=1}^{N_{\text{at}}} K_{1,I}, \qquad K_{1,I} = K_{1,I}^{(2)} + K_{1,I}^{(1)},
   ```

   where `|K₁^HF − K₁^Var|` and `|∑ K₁,I − K₁^HF|` verify linear-response algebraic self-consistency (`≤ 10⁻⁹ meV` / `≤ 10⁻¹³ meV`), while `|K₁^HF − K₁^Ward|` tests global `SO(3)` spin-rotation invariance across `MC-PBE` and its dual-jet kernel. Against two-direction `MC-PBE` SCF total-energy differences (`MAE = K₁ + K₂ + ...`, [`results/vyvanse_feature1_mcpbe.json`](./results/vyvanse_feature1_mcpbe.json)), `K₁^HF` gives `+1.332` vs. `+1.353 meV` on `yco5_6` and `−0.0096` vs. `−0.0109 meV` on `hcp_co_12`.

**Usage in `pw.x` (`&SYSTEM`):**
```fortran
&SYSTEM
  noncolin       = .true.
  lspinorb       = .true.
  mc_pbe         = .true.
  l_k1_dfpt      = .true.
  k1_rot_axis(1) = 0.0, k1_rot_axis(2) = 1.0, k1_rot_axis(3) = 0.0
  k1_dfpt_tol    = 1.0d-7
  k1_dfpt_out    = 'k1_dfpt.json'
/
```

**H100 Verification ([`results/vyvanse_feature2_k1_core.json`](./results/vyvanse_feature2_k1_core.json), [`results/vyvanse_feature2_k1_prod.json`](./results/vyvanse_feature2_k1_prod.json)):**

| System | k-mesh | Total Wall (SCF + DFPT) | FGMRES Iters | K<sub>1</sub><sup>HF</sup> (meV) | \|K<sub>1</sub><sup>HF</sup> − K<sub>1</sub><sup>Var</sup>\| | \|K<sub>1</sub><sup>HF</sup> − K<sub>1</sub><sup>Ward</sup>\| | \|∑<sub>I</sub> K<sub>1,I</sub> − K<sub>1</sub><sup>HF</sup>\| | \|<b>M</b><sub>1</sub><sup>⊥</sup>\| (μ<sub>B</sub>) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hcp_co_12` | 12×12×8 | **30.15 s** (21.03 s DFPT)\* | 9 | `-0.009567` | `1.20e-11` | `6.90e-07` | `5.90e-15` | `1.63e-18` |
| `yco5_6` | 6×6×6 | **72.06 s** (54.86 s DFPT)\* | 12 | `+1.332247` | `9.56e-10` | `1.74e-05` | `0.00e+00` | `2.09e-15` |
| `yfe11ti_2`† | 2×2×2 | **63.51 s** (51.21 s DFPT) | 20 | `-0.894662` | `4.51e-10` | `6.84e-05` | `2.95e-15` | `1.78e-12` |
| `yco5_10`‡ | 10×10×8 | **187.22 s** (137.64 s DFPT) | 9 | `+1.441413` | `1.00e-09` | `2.28e-05` | `5.90e-15` | `7.32e-15` |
| `yfe11ti_4`†‡ | 4×4×4 | **212.26 s** (167.32 s DFPT) | 17 | `+0.127541` | `1.51e-11` | `9.16e-06` | `3.39e-14` | `8.24e-13` |

*\*Timing comparison: single-orientation K<sub>1</sub> DFPT is **4.61× faster** than **upstream QE 7.6** 2-direction SCF on `hcp_co_12` (`139.11 s → 30.15 s`) and **2.60× faster** on `yco5_6` (`187.50 s → 72.06 s`), but **2.6×–3.1× slower** than Quantum-VYVANSE's own 2-direction `MC-PBE` SCF (`11.75 s` and `23.14 s` in `vyvanse_feature1_mcpbe.json`). Use K<sub>1</sub> DFPT when you want direct K<sub>1</sub> free of finite-difference subtraction / K<sub>2</sub> mixing and exact per-site K<sub>1,I</sub> attribution.*
*†The sign flip on `YFe₁₁Ti` (`−0.895 meV` at `2×2×2` → `+0.128 meV` at `4×4×4`) shows that `YFe₁₁Ti` is **not k-mesh converged** at these test grids; these runs benchmark solver convergence and site-symmetry decomposition, not converged production MAE.*
*‡`yco5_10` and `yfe11ti_4` (`vyvanse_feature2_k1_prod.json`) were archived from the standalone `--qe76` build.*

**Example Exact Site Decomposition — YCo<sub>5</sub> (`yco5_10`, K<sub>1</sub> = +1.441413 meV/f.u.):**

| Wyckoff Site | Multiplicity | K<sub>1,I</sub><sup>(2)</sup> (meV/atom) | K<sub>1,I</sub><sup>(1)</sup> (meV/atom) | K<sub>1,I</sub> (meV/atom) | Site Subtotal (meV/f.u.) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `Y (1a)` | 1 | `+61.5523` | `-61.5117` | `+0.0406` | `+0.0406` |
| `Co (2c)` | 2 | `+28.9513` | `-28.6895` | `+0.2618` | `+0.5236` |
| `Co (3g)` | 3 | `+28.5467` / `+28.8939` | `-28.1841` / `-28.6366` | `+0.3627` (×1), `+0.2573` (×2) | `+0.8772` |
| **Sum** | **6 atoms** | | | **Residual vs. K<sub>1</sub><sup>HF</sup>: `5.90e-15 meV`** | **`+1.4414` meV** |

---

### Feature 3: Spherical Open-Core 4f + Rank-14 Pauli Shift + 14-Orbital Multiplet CI

**Motivation.** Standard Kohn–Sham DFT and DFT+U treat localized lanthanide 4f electrons as single Slater determinants of itinerant bands, producing artificial 4f–3d hybridization, uncontrolled self-interaction errors, and broken Russell–Saunders / J-mixing multiplet structure—failing to predict the strong uniaxial anisotropy of SmCo<sub>5</sub> or the spin-reorientation transition T<sub>SR</sub> of Nd<sub>2</sub>Fe<sub>14</sub>B.

**Implementation (`PW/src/qe_opencore_4f.f90` + `companion/qe_opencore_4f_ci.py`).**
1. **Inside `pw.x` (`opencore_4f = .true.`):** For each rare-earth species with `opencore_n4f(ityp) > 0`, Quantum-VYVANSE removes the n<sub>4f</sub> localized 4f electrons from the valence count, freezes their exact spherical atomic 4f radial density ρ<sub>4f</sub><sup>sph</sup>(r) into the Hartree + XC potential in `v_of_rho`, and injects a **rank-14 Pauli orthogonalization shift projector** directly inside `h_psi`:

   ```math
   \hat{V}_{\text{Pauli}} = \Delta \sum_{I \in \text{RE}} \sum_{m=-3}^{3} \sum_{\sigma \in \{\uparrow, \downarrow\}} |\phi_{4f, I m \sigma}\rangle \langle \phi_{4f, I m \sigma}|, \qquad \Delta = \text{opencore\_shift\_ry}\ (\text{default } 2.5\text{ Ry}).
   ```

   This prevents valence 5d/6s/3d states from collapsing into the unpopulated 4f shell without distorting the crystal potential. At the end of SCF, `pw.x` exports the converged effective potential V<sub>eff</sub>(<b>r</b>) and spin-exchange field <b>B</b><sub>xc</sub>(<b>r</b>) to `opencore_export_dir`.
2. **Companion Multiplet CI (`companion/qe_opencore_4f_ci.py`):** Projects the exported DFT fields onto each lanthanide site via exact **Fourier–Bessel** integrals to extract the Wybourne crystal-field parameters B<sub>k</sub><sup>q</sup> (k = 2, 4, 6) and the open-core 3d–4f exchange field B<sub>ex</sub><sup>OC</sup>, then diagonalizes a **14-spin-orbital 4f<sup>n</sup> multiplet CI Hamiltonian** (`2,002` Slater determinants for Sm<sup>3+</sup>, `364` for Nd<sup>3+</sup>). **Modeling caveats:** while B<sub>k</sub><sup>q</sup> and B<sub>ex</sub><sup>OC</sup> come from the DFT open-core potential (with `compute_multisite_anisotropy` currently averaging B<sub>ex</sub><sup>OC</sup> across inequivalent RE sites into a single scalar, e.g. `679.4 T` and `729.4 T` → `704.4 T` in Nd<sub>2</sub>Fe<sub>14</sub>B), the finite-T CI model is **semi-empirical / DFT-parameterized**: it uses tabulated free-ion Slater/SOC parameters (F<sup>2</sup>, F<sup>4</sup>, F<sup>6</sup>, ζ<sub>4f</sub>), hardcoded compound-specific experimental Curie temperatures (`T_C = 1000 K` in the `Sm3+` preset for SmCo<sub>5</sub> and `585 K` in the `Nd3+` preset for Nd<sub>2</sub>Fe<sub>14</sub>B—adjust `ION_PRESETS` before applying to other Sm/Nd phases), a Kuz'min m<sub>3d</sub>(T) curve (`s = 0.35`), and Callen–Callen m<sup>3</sup> scaling for K<sub>1</sub><sup>(3d)</sup>(T).

**Usage in `pw.x` (`&SYSTEM`) + Companion CLI:**
```fortran
&SYSTEM
  noncolin            = .true.
  lspinorb            = .true.
  mc_pbe              = .true.
  opencore_4f         = .true.
  opencore_n4f(1)     = 5.0          ! Sm3+ (4f^5); use 3.0 for Nd3+ (4f^3)
  opencore_shift_ry   = 2.5          ! rank-14 Pauli orthogonalization shift (Ry)
  opencore_export_dir = './export'
/
```
```bash
python3 companion/qe_opencore_4f_ci.py \
  ./export/opencore_meta.json \
  --ion Sm3+ \
  --k1-3d-mev 1.50 \
  --out smco5_ci.json
```

**H100 Verification ([`results/vyvanse_feature3_smco5.json`](./results/vyvanse_feature3_smco5.json), [`results/vyvanse_feature3_nd2fe14b.json`](./results/vyvanse_feature3_nd2fe14b.json)):**
- **SmCo<sub>5</sub> Pauli Orthogonalization Ablation:** Turning on Δ = 2.5 Ry reduces spurious valence 4f leakage by **197×** (`0.5164 e` at Δ = 0 → `0.0026 e` at Δ = 2.5 Ry).
- **SmCo<sub>5</sub> (Sm<sup>3+</sup>, 2,002-dim CI):** B<sub>20</sub> = −49.19 meV, B<sub>ex</sub><sup>OC</sup> = 481.70 T, **`300 K` K<sub>1</sub> = +15.350 meV/f.u. = +28.59 MJ/m<sup>3</sup>** (vs. `~17.2 MJ/m³` exp., `+66%` overestimate—reflecting the known tendency of PBE/open-core potentials to overestimate `|B₂₀|` and `B_ex` in SmCo<sub>5</sub>; total run including SCF + K<sub>1</sub><sup>(3d)</sup> DFPT + CI: `119.12 s`, `6,355 MiB` VRAM).
- **68-Atom Nd<sub>2</sub>Fe<sub>14</sub>B (Nd<sup>3+</sup>, 364-dim CI):** Converged in **30 SCF iterations** (`413.78 s`, `21,713 MiB` VRAM vs. 105 iterations with standard mixing; archived on the standalone `--qe76` build using `K₁^(3d) = 0.282 meV/f.u.` from our earlier `K₁` DFPT run); Nd(4f) B<sub>20</sub> = +40.98 meV, B<sub>ex</sub><sup>OC</sup> = 679.43 T; Nd(4g) B<sub>20</sub> = +77.99 meV, B<sub>ex</sub><sup>OC</sup> = 729.42 T (site-averaged `704.4 T` in CI); low-T easy-cone canting θ<sub>eq</sub>(10 K) = 25° (exp. `30.6°`); spin-reorientation transition **T<sub>SR</sub> = 124.9 K** (exp. `135 K`); **`300 K` K<sub>1</sub> = +7.818 meV/f.u. = +5.30 MJ/m<sup>3</sup>** (exp. `4.9 MJ/m³`).

---

## GPU Architecture & Runtime Switches

Quantum-VYVANSE combines two complementary acceleration layers:

1. **Core `pw.x` SCF + Noncollinear EXX + Magnetic DFPT Engine (Quantum-VYVANSE original):**
   - **1D phase-tiled separable nonlocal projectors** (`QE_GPU_TILED_VKB=1`): eliminates materializing the huge O(N<sub>pw</sub> N<sub>kb</sub>) `vkb` matrix on large supercells (`−234 MiB` net peak VRAM on `fe64_soc`) while fusing `calbec`/`add_vuspsi` into high-occupancy GPU tiles (automatically disabled when forces or stress are requested).
   - **Ozaki-II CRT INT8 Tensor Core FP64-emulated GEMMs** (`QE_GPU_OZAKI=1`): accelerates tall-skinny `cegterg` / subspace projection GEMMs on Hopper/Ampere Tensor Cores while retaining exact FP64 convergence.
   - **Coarse-k Multigrid Continuation** (`QE_GPU_MG_SCF=1`, plus opt-in Collinear-to-SOC predictor `QE_GPU_COL_PRED=0`): converges charge and spin rapidly on a coarse k-subset (`nks ≥ 6`) before handing off cleanly to exact fine-grid noncollinear+SOC polish to the user's exact `conv_thr`.
   - **GPU Spin-Aware Kerker + Barat–Levitt–Torrent (2026) Stoner–LDOS Mixer** (`QE_GPU_MIX=1`, `QE_GPU_STONER_MIX=-1` auto for `nat ≥ 24`): GPU-resident spin-aware Kerker Broyden cuts iterations on medium cells (e.g., 13-atom `yfe11ti_4` 48 → 20 iters alongside coarse-k MG), while zero-extra-FFT GPU `LDOS(r)` Stoner preconditioning activates automatically for `nat ≥ 24` (`fe32_soc` 32 → 14 iters, `fe64_soc` 45 → 15 iters, 68-atom Nd<sub>2</sub>Fe<sub>14</sub>B 105 → 30 iters).
   - **Hopper SRAM-Fused 2D-XY FFT + Spin Potential** (`QE_GPU_SRAM_FFT=1`), **Multi-Stream k-Point Concurrency** (`QE_GPU_KSTREAMS=-1`), **Device-Resident `evc` Cache** (`QE_GPU_EVC_CACHE=1`), **Mixed-Precision Early Davidson + Locking** (`QE_GPU_SAFE_MIXED=1`, `QE_GPU_DAV_LOCK=1`), and opt-in **Fused GPU Real-Space V<sub>NL</sub>** (`QE_GPU_REALSPACE_VNL=0`, off by default because reciprocal 1D-phase tiling is faster on dense close-packed supercells) — all automatically latching to exact FP64 reciprocal-space evaluation for the final polish iterations.
   - **Noncollinear+SOC GPU `EXX` (`PW/src/exx_bp.f90`):** Device-resident spinor `exxinit` and L2-blocked batched spinor `vexx_fast_main_nc_{dp,sp}` supporting `domag = .true.` and `QE_EXX_SP=0/1`.
2. **GPU `ph.x` DFPT & Collinear Hybrid `EXX` Engine (from Discovered Materials' `dm_qe`):**
   - Full device-resident phonon DFPT (`PHonon/PH/*_dev.f90`, `beta_cache.f90`), batched collinear GPU `exxinit` / `vexx_bp_k_gpu_fast` (with USPP/PAW EXX augmentation, forces, and stress), and small-subspace host-LAPACK fallback in `LAXlib/cdiaghg.f90`.

All runtime switches match their actual defaults in `patches/qe_gpu_accel_mod.f90`, `patches/qe_gpu_accel.cu`, and `patches/qe_k1_dfpt.f90`:

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `QE_GPU_COL_PRED` | `0` | Opt-in collinear-to-SOC continuation predictor (`1` enables; off by default due to FR semi-core SOC splitting) |
| `QE_GPU_MG_SCF` | `1` | Coarse-k multigrid SCF continuation (`nks ≥ 6`, skipped for `opencore_4f`; `0` disables) |
| `QE_GPU_STONER_MIX` | `-1` | Barat–Levitt–Torrent Stoner–LDOS magnetic SCF preconditioner (`-1` = auto `nat ≥ 24`, `0` = off, `1` = force on) |
| `QE_GPU_SRAM_FFT` | `1` | Hopper SRAM-fused 2D-XY FFT + spin potential (`nnr_s ≥ 65536 && smem_f32 ≤ 48 KiB`; `0` disables) |
| `QE_GPU_OZAKI` | `1` | Ozaki-II INT8 Tensor Core FP64-emulated tall-skinny GEMMs (`0` uses cuBLAS FP64) |
| `QE_GPU_TILED_VKB` | `1` | 1D phase-tiled separable nonlocal projectors (`0` uses standard `vkb`; auto-disabled when forces/stress are on) |
| `QE_GPU_REALSPACE_VNL` | `0` | Opt-in early-SCF GPU real-space V<sub>NL</sub> pass with reciprocal polish latch (`1` enables) |
| `QE_GPU_SAFE_MIXED` | `1` | Early-SCF mixed-precision Davidson with automatic exact FP64 latch (`0` disables) |
| `QE_GPU_KSTREAMS` | `-1` (`auto`) | Multi-stream k-point worker concurrency (`-1` = auto `W=6`/`W=2` on `-np 1`, `0`/`1` disables) |
| `QE_GPU_EVC_CACHE` | `1` | Device-resident `evc` cache across SCF iterations (auto-flushed on `disk_io` / `EXX` / forces / stress) |
| `QE_EXX_NC_FAST` | `1` | GPU-resident noncollinear+SOC `exxinit` & batched spinor `vexx` (`0` uses stock path) |
| `QE_EXX_FAST` | `1` | GPU-resident collinear batched `vexx` (`dm_qe` engine; `0` uses stock path) |
| `QE_EXX_SP` | `0` | Single-precision pair FFTs in `vexx` (`0` = exact FP64, `1` = SP pair FFTs) |
| `QE_GPU_K1_STONER` | `2` | K<sub>1</sub> DFPT FGMRES preconditioner (`2` = coarse-k TF32 inner-GMRES, `0` = Wave 5 baseline, `1`/`3`/`5` = Woodbury variants) |
| `QE_GPU_K1_DEFLATE` | `0` | Opt-in conduction-subspace deflation inside K<sub>1</sub> DFPT Sternheimer CG (`1` enables) |

---

## Building & Verifying

### Prerequisites
- Linux x86\_64 with an NVIDIA Ampere/Hopper/Blackwell GPU (`sm_80` / `sm_90` / `sm_100`)
- NVIDIA HPC SDK (`nvfortran`, `nvc++`, `nvcc`, `cuBLAS`, `cuSOLVER`, `cuFFT`, OpenMPI) — tested with NVHPC 25.5 / CUDA 12.9
- `git`, `m4`, `python3` with `numpy` and `scipy`

### One-Command Build

```bash
# Default unified build (dm_qe@459623780 + Quantum-VYVANSE: GPU pw.x, ph.x, NC/collinear EXX, Features 1–3)
./scripts/build_vyvanse.sh --prefix /opt/qe-vyvanse --cuda-cc 90

# Optional standalone build on pure upstream QE 7.6 (without dm_qe ph.x/collinear EXX)
./scripts/build_vyvanse.sh --qe76 --prefix /opt/qe-vyvanse-76 --cuda-cc 90
```

> **Runtime tip:** Always export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NO_STOP_MESSAGE=1` when running single-rank NVHPC GPU builds to avoid OpenBLAS host-thread contention.

### Running the Verification Suites

```bash
source scripts/qe_env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export QE_PW_BIN=/opt/qe-vyvanse/bin/pw.x

# 1. Noncollinear+SOC SCF parity & benchmark suite (9 cases vs. upstream oracle)
python3 benchmarks/qe_verifier.py \
  --pw "$QE_PW_BIN" --omp 1 --pseudo-dir ./pseudos --work-dir ./work/soc_core \
  --cases hcp_co_12,yco5_6,yfe11ti_2 --oracle results/upstream_oracle_core.json \
  --out results/run_soc_core.json
python3 benchmarks/qe_verifier.py \
  --pw "$QE_PW_BIN" --omp 1 --pseudo-dir ./pseudos --work-dir ./work/soc_large \
  --cases yco5_10,yfe11ti_4,fe32_soc,fe64_soc --oracle results/upstream_oracle_large.json \
  --out results/run_soc_large.json

# 2. Feature 1: MC-PBE CUDA unit tests, Hessian symmetry & SO(3) invariance
python3 benchmarks/verify_feature1_mcpbe.py

# 3. Feature 2: Single-orientation K1 DFPT (HF = Var = Ward = sum K1_I)
python3 benchmarks/bench_k1_dfpt.py \
  --tag core --pw "$QE_PW_BIN" --cases hcp_co_12,yco5_6,yfe11ti_2 \
  --work-root ./work/k1_core --out results/run_k1_core.json

# 4. Feature 3: Open-core 4f + Pauli ablation + 14-orbital CI (SmCo5 & Nd2Fe14B)
python3 benchmarks/verify_feature3_opencore_ci.py

# 5. Noncollinear+SOC HSE06+SOC hybrid benchmark suite
#    (Si_r.upf, Mo-PBE.upf, S-PBE.upf, Au_ONCV_PBE_FR_.upf are read from QE_EXX_PSEUDO_DIR;
#     co_hse_soc_mag uses ./pseudos/Co.upf)
QE_EXX_PSEUDO_DIR=/opt/qe-vyvanse/pseudo python3 benchmarks/bench_nc_exx_soc.py vyvanse results/run_nc_exx_soc.json
```

---

## Repository Structure

```text
Quantum-VYVANSE/
├── LICENSE                         # Verbatim GNU General Public License v2.0 (GPL-2.0-or-later)
├── THIRD_PARTY_NOTICES.md          # Complete attribution & provenance (QE, dm_qe, ONCVPSP/PseudoDojo)
├── README.md
├── patches/
│   ├── dm_qe_plus_wave6_unified.patch      # Unified patch for dm_qe@459623780 (recommended)
│   ├── qe76_gpu_accel_and_features.patch   # Standalone patch for unmodified upstream QE 7.6
│   ├── qe_gpu_accel.cu                     # Core CUDA acceleration kernels
│   ├── qe_mc_pbe.cu                        # Smooth MC-PBE & exact dual-jet linear-response kernel
│   ├── qe_gpu_accel_mod.f90                # Runtime flags, pools & continuation controller
│   ├── qe_gpu_wrappers.f90                 # ISO C/CUDA wrappers & Davidson/subspace hooks
│   ├── qe_k1_dfpt.f90                      # Single-orientation self-consistent K1 DFPT driver
│   ├── qe_opencore_4f.f90                  # Spherical 4f open-core & rank-14 Pauli shift
│   └── apply_{nc_exx_gpu,qe_accel,qe_features}.py
├── companion/
│   └── qe_opencore_4f_ci.py                # Fourier-Bessel B_k^q / B_ex extractor & 4f^n multiplet CI
├── scripts/
│   ├── build_vyvanse.sh                    # One-command reproducible GPU build script
│   ├── qe_env.sh                           # NVHPC / CUDA environment helper
│   ├── bootstrap_qe.sh                     # Unmodified upstream QE 7.6 GPU oracle builder
│   ├── psml_to_upf.py                      # PSML -> UPF v2 converter
│   └── run_baseline_profile.sh             # Nsight Systems profiling helper
├── benchmarks/                             # Automated verifiers & microbenchmarks
├── pseudos/                                # Fully relativistic ONCVPSP / PseudoDojo UPF tables
└── results/                                # Curated idle-H100 JSON benchmark & parity receipts
```

---

## Credits, Citations & License

Quantum-VYVANSE is released under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** — see [`LICENSE`](./LICENSE) and [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for complete copyright, license, and provenance notices.

- **Quantum ESPRESSO** (<https://www.quantum-espresso.org>, `GPL-2.0-or-later`): Copyright (C) Quantum ESPRESSO Foundation and contributors. Please cite:
  - P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **21**, 395502 (2009).
  - P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
  - P. Giannozzi *et al.*, *J. Chem. Phys.* **152**, 154105 (2020).
- **Discovered Materials — `dm_qe`** (<https://github.com/discovered-materials/dm_qe>, commit `459623780`, [technical blog](https://discoveredmaterials.com/research/accelerating-quantum-espresso/), `GPL-2.0-or-later`): Copyright (C) Discovered Materials and Quantum ESPRESSO contributors. Quantum-VYVANSE's unified build directly builds upon `dm_qe`'s GPU-resident `ph.x` DFPT engine, batched collinear hybrid `EXX` engine (`exx_bp.f90`), and small-n host-LAPACK `cdiaghg` fallback, and extends its `exx_bp.f90` architecture to full noncollinear + spin-orbit coupling (`noncolin`, `lspinorb`, `domag`).
- **Pseudopotentials (`pseudos/*.upf`):** ONCVPSP (D. R. Hamann, *Phys. Rev. B* **88**, 085117 (2013)) and PseudoDojo (M. J. van Setten *et al.*, *Comput. Phys. Commun.* **226**, 39 (2018)).
- **Algorithmic references:** Barat–Levitt–Torrent (2026) Stoner–LDOS magnetic SCF preconditioning (`arXiv:2606.26693`); Ozaki-II CRT INT8 Tensor Core FP64-emulated GEMMs; smooth multicollinear XC functionals (Scalmani & Frisch, *J. Chem. Theory Comput.* **8**, 2193 (2012); Bulik *et al.*, *Phys. Rev. B* **87**, 035117 (2013)).
