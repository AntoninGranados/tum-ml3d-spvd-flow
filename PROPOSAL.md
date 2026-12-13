Team: Antonin GRANADOS, Colin MARMOND

# Proposal 2: Sparse Point-Voxel Diffusion

Paper: [Efficient and Scalable Point Cloud Generation with Sparse Point-Voxel Diffusion Models](https://arxiv.org/abs/2408.06145) (SPVD, Romanelis et al., 2024). Code: [github.com/JohnRomanelis/SPVD](https://github.com/JohnRomanelis/SPVD) (PyTorch + torchsparse)

## Dataset

- ShapeNet, with at least 2 new categories besides Airplane, Chair and Car used for unconditional generation in the paper (e.g. Lamp, Sofa).
- Objaverse-LVIS subset (a few categories, sampled to point clouds) as the new public dataset. The paper uses only ShapeNet and PartNet, and names Objaverse only as future work.

## Modifications

- **Flow matching instead of DDPM.** Keep the SPVD U-Net, but train it with a conditional flow-matching / rectified-flow objective: interpolate linearly between data and noise and regress the velocity, with a continuous time embedding. Sample with an ODE solver (Euler / Heun).
- **Adaptive multi-resolution voxelisation.** SPVD voxelises at a fixed resolution. Make the voxel size adapt: coarse voxels at high noise levels and finer ones as the shape emerges (timestep-dependent schedule), then density-adaptive, octree-style refinement where cells holding many points are subdivided.
- **Self-conditioning for iterative generation.** Feed the model its own previous clean-shape estimate as extra input features. In training, half the time run a first pass with stop-gradient and concatenate its prediction; at sampling time, reuse the prediction from the previous step.

## Milestones

1. Baseline: reproduce SPVD on one ShapeNet category, prepare the new ShapeNet categories and the Objaverse-LVIS subset, and set up evaluation (1-NNA, CD, EMD, sampling time).
2. Flow matching: replace DDPM training and sampling with flow matching, and compare quality vs. number of sampling steps against DDPM/DDIM.
3. Self-conditioning and adaptive voxelisation: add self-conditioning to the flow-matching model, then timestep- and density-adaptive voxel resolution; measure the gain and the memory/runtime cost of each.
4. Final evaluation: train the best configuration on all datasets, run the ablations against the SPVD baseline, and prepare the report and presentation.
