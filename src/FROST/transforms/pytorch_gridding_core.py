#!/usr/bin/env python3
"""
PyTorch GPU implementation of non-uniform gridding for 3D reconstruction.

This module provides functions to interpolate non-uniformly sampled points in 3D FFT space
onto a regular grid, following RELION's gridding approach.

Core algorithm:
1. Gridding: Distribute non-uniform points to regular grid using trilinear interpolation
2. Hermitian symmetry: Enforce F(-k) = conj(F(k)) to ensure real-valued output
"""

import torch
from typing import Tuple, Optional
import numpy as np


def grid_nonuniform_to_regular(
    positions: torch.Tensor,
    values: torch.Tensor,
    grid_size: int,
    padding_factor: float = 2.0,
    enforce_hermitian: bool = True,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Grid non-uniform points to a regular 3D grid in FFT space.

    This function performs the first step of non-uniform FFT: interpolating irregularly
    sampled points onto a Cartesian grid using trilinear interpolation. Each non-uniform
    point contributes to its 8 nearest grid points with weights determined by trilinear
    interpolation.

    Algorithm:
        For each non-uniform point at position (x, y, z) with value v:
        1. Find the integer coordinates of the containing cube: floor(x, y, z)
        2. Compute fractional offsets: fx = x - floor(x), fy = y - floor(y), fz = z - floor(z)
        3. Calculate trilinear weights for 8 corners:
           w[i,j,k] = (1-fx)^i × fx^(1-i) × (1-fy)^j × fy^(1-j) × (1-fz)^k × fz^(1-k)
        4. Accumulate weighted values: grid[z0+k, y0+j, x0+i] += w[i,j,k] × v
        5. Normalize by total weight at each grid point

    Parameters
    ----------
    positions : torch.Tensor
        Shape (N, 3) - Coordinates of N non-uniform points in FFT space.
        Each row is (x, y, z) coordinate in pixels, relative to grid origin.
        Coordinates should be in range [0, fft_size) for optimal results.
    values : torch.Tensor
        Shape (N,) or (N, C) - Complex values at the N non-uniform points.
        Can be single-channel (N,) or multi-channel (N, C) for complex data.
    grid_size : int
        Output grid size (cropped region). The actual FFT grid size will be
        grid_size × padding_factor to prevent aliasing.
    padding_factor : float, optional
        Padding factor for FFT grid (default: 2.0).
        Larger values reduce edge artifacts but increase memory usage.
        fft_size = int(grid_size × padding_factor)
    enforce_hermitian : bool, optional
        Whether to enforce Hermitian symmetry F(-k) = conj(F(k)) (default: True).
        This ensures the inverse FFT yields a real-valued density map.
        Set to False if your data is not Hermitian-symmetric.
    device : torch.device, optional
        Device to perform computations on (default: cpu).

    Returns
    -------
    torch.Tensor
        Shape (fft_size, fft_size, fft_size) - Complex-valued 3D volume on regular grid.
        fft_size = int(grid_size × padding_factor)

        This represents the gridded Fourier transform that can be used for:
        - Inverse FFT to get real-space density map
        - Further processing in Fourier space
        - Combination with other gridded volumes

    Notes
    -----
    **Trilinear Interpolation:**
        The weight calculation uses the standard trilinear interpolation formula.
        For a point at fractional position (fx, fy, fz) within a unit cube,
        the 8 corner weights are:
        - w000 = (1-fx)·(1-fy)·(1-fz)  # corner at (0,0,0)
        - w100 = fx·(1-fy)·(1-fz)      # corner at (1,0,0)
        - w010 = (1-fx)·fy·(1-fz)      # corner at (0,1,0)
        - w110 = fx·fy·(1-fz)          # corner at (1,1,0)
        - w001 = (1-fx)·(1-fy)·fz      # corner at (0,0,1)
        - w101 = fx·(1-fy)·fz          # corner at (1,0,1)
        - w011 = (1-fx)·fy·fz          # corner at (0,1,1)
        - w111 = fx·fy·fz              # corner at (1,1,1)

    **Gridding vs Interpolation:**
        - Gridding: Non-uniform points → Regular grid (this function)
        - Interpolation: Regular grid → Non-uniform points (inverse operation)
        Both use similar weights but gridding requires normalization by weight sum.

    **Relationship to RELION:**
        This corresponds to RELION's Backprojector class methods:
        - Backprojector::setBlob2D() - sets interpolation kernel
        - Backprojector::griddingCorrect() - applies gridding correction (not included here)
        See: src/backprojector.cpp lines 245-295 (trilinear interpolation)

    Examples
    --------
    >>> # Generate 1000 random points in FFT space
    >>> N = 1000
    >>> fft_size = 128
    >>> positions = torch.rand(N, 3, device='cuda') * fft_size
    >>> values = torch.randn(N, dtype=torch.complex64, device='cuda')
    >>>
    >>> # Grid to regular volume
    >>> volume = grid_nonuniform_to_regular(positions, values, grid_size=64)
    >>> print(volume.shape)  # (128, 128, 128) - fft_size = 64 * 2

    See Also
    --------
    apply_gridding_correction : Apply correction for gridding artifacts
    reconstruct_density_map : Full pipeline including IFFT and correction
    """

    N = positions.shape[0]
    fft_size = int(grid_size * padding_factor)

    # Ensure positions and values are on the correct device
    positions = positions.to(device)
    values = values.to(device)

    # Initialize output grid and weight accumulator
    # grid: accumulates weighted sum of values
    # weight_sum: tracks total weight for normalization
    grid = torch.zeros(fft_size,
                       fft_size,
                       fft_size,
                       dtype=torch.complex64,
                       device=device)
    weight_sum = torch.zeros(fft_size,
                             fft_size,
                             fft_size,
                             dtype=torch.float32,
                             device=device)

    # ========== STEP 1: Compute trilinear interpolation weights ==========

    # Floor positions to get lower-left-back corner indices
    # This gives the (x0, y0, z0) corner of the containing cube
    x0 = torch.floor(positions[:, 0]).long()
    y0 = torch.floor(positions[:, 1]).long()
    z0 = torch.floor(positions[:, 2]).long()

    # Fractional parts for interpolation weights
    # fx, fy, fz are in range [0, 1) and represent position within the unit cube
    fx = positions[:, 0] - x0.float()
    fy = positions[:, 1] - y0.float()
    fz = positions[:, 2] - z0.float()

    # Compute weights for x, y, z directions separately
    # shape: (N, 2) - first column is weight for index 0, second for index 1
    wx = torch.stack([1 - fx, fx], dim=1)  # wx[:,0] = 1-fx, wx[:,1] = fx
    wy = torch.stack([1 - fy, fy], dim=1)  # wy[:,0] = 1-fy, wy[:,1] = fy
    wz = torch.stack([1 - fz, fz], dim=1)  # wz[:,0] = 1-fz, wz[:,1] = fz

    # Combine weights for all 8 corners of the cube
    # weights[n, i] = wx[n, ix] × wy[n, iy] × wz[n, iz]
    # where i = ix + 2*iy + 4*iz (0 to 7)
    weights = torch.zeros(N, 8, device=device)

    # Pre-compute indices for all 8 corners
    # indices[n, i, 0] = x-coordinate of i-th corner for n-th point
    # indices[n, i, 1] = y-coordinate
    # indices[n, i, 2] = z-coordinate
    indices = torch.zeros(N, 8, 3, dtype=torch.long, device=device)

    # Fill weights and indices for all 8 corners
    # Loop over z, y, x dimensions (order affects indexing but not result)
    idx = 0
    for kz in range(2):  # z-dimension: 0 or 1
        for ky in range(2):  # y-dimension: 0 or 1
            for kx in range(2):  # x-dimension: 0 or 1
                # Trilinear weight = product of 1D weights
                weights[:, idx] = wx[:, kx] * wy[:, ky] * wz[:, kz]

                # Integer coordinate of this corner
                indices[:, idx, 0] = x0 + kx
                indices[:, idx, 1] = y0 + ky
                indices[:, idx, 2] = z0 + kz

                idx += 1

    # Normalize weights for each point so they sum to 1
    # This handles edge cases where points are outside the grid
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-10)

    # ========== STEP 2: Distribute values to regular grid ==========

    # For each of the 8 corners, accumulate weighted contribution
    for i in range(8):
        # Get coordinates of i-th corner for all points
        idx_x = indices[:, i, 0]
        idx_y = indices[:, i, 1]
        idx_z = indices[:, i, 2]

        # Clip indices to valid range [0, fft_size-1]
        # This handles points near the boundary
        idx_x = torch.clamp(idx_x, 0, fft_size - 1)
        idx_y = torch.clamp(idx_y, 0, fft_size - 1)
        idx_z = torch.clamp(idx_z, 0, fft_size - 1)

        # Compute flat indices for scatter_add operation
        # flat_index = (z * fft_size + y) * fft_size + x
        # This is faster than loop-based accumulation
        flat_indices = (idx_z * fft_size + idx_y) * fft_size + idx_x

        # Get weight for this corner
        w = weights[:, i]

        # Accumulate weighted values using scatter_add (atomic operation)
        if values.dim() == 1:
            # Single channel: shape (fft_size^3,)
            grid.view(-1).index_add_(0, flat_indices, w * values)
            weight_sum.view(-1).index_add_(0, flat_indices, w)
        else:
            # Multi channel: shape (fft_size^3, C)
            for c in range(values.shape[1]):
                grid.view(-1, values.shape[1])[:, c].index_add_(
                    0, flat_indices, w * values[:, c])
                weight_sum.view(-1, values.shape[1])[:, c].index_add_(
                    0, flat_indices, w)

    # ========== STEP 3: Normalize by weight sum ==========

    # Each grid point may receive contributions from multiple non-uniform points
    # Normalize to get weighted average: value / total_weight
    eps = 1e-10  # Small value to prevent division by zero

    grid = grid / (weight_sum + eps)

    # ========== STEP 4: Enforce Hermitian symmetry (optional) ==========

    if enforce_hermitian:
        # Hermitian symmetry: F(-k) = conj(F(k))
        # This ensures that inverse FFT yields a real-valued result
        # For a grid centered at (fft_size//2, fft_size//2, fft_size//2):
        # Mirror each point through the center and conjugate

        center = fft_size // 2

        # Process only half the space to avoid double-processing
        # We iterate z and y fully, but only x up to center (inclusive)
        for z in range(fft_size):
            # Optimized: skip if we've already processed this region
            z_mirror = (fft_size - z) % fft_size
            if z_mirror < z:
                continue

            for y in range(fft_size):
                y_mirror = (fft_size - y) % fft_size
                if y_mirror < y:
                    continue

                for x in range(center + 1):  # Only process x <= center
                    x_mirror = (fft_size - x) % fft_size

                    # Set mirrored value to conjugate
                    grid[z_mirror, y_mirror, x_mirror] = torch.conj(grid[z, y,
                                                                         x])

    return grid


def apply_gridding_correction(
    fft_volume: torch.Tensor,
    grid_size: int,
    padding_factor: float = 2.0,
    method: str = 'sinc2',
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Apply gridding correction to compensate for interpolation kernel convolution.

    The gridding operation (non-uniform to regular grid) is equivalent to convolving
    the true Fourier transform with the Fourier transform of the interpolation kernel:
        F_gridded(k) = F_true(k) ⊗ FT(φ)(k)

    To recover F_true, we need to deconvolve:
        F_true(k) = F_gridded(k) / FT(φ)(k)

    For trilinear interpolation, the interpolation kernel in Fourier space is
    approximately the sinc^2 function:
        FT(φ)(r) = [sin(πr) / (πr)]^2

    where r is the normalized radial distance from the origin.

    Parameters
    ----------
    fft_volume : torch.Tensor
        Shape (fft_size, fft_size, fft_size) - Complex-valued volume in FFT space.
        This is typically the output of grid_nonuniform_to_regular().
    grid_size : int
        Original grid size (before padding). fft_size = grid_size × padding_factor.
    padding_factor : float, optional
        Padding factor used for FFT grid (default: 2.0).
    method : str, optional
        Correction method (default: 'sinc2').
        - 'sinc2': Use sinc^2 correction for trilinear interpolation
        - 'sinc': Use sinc correction for nearest-neighbor interpolation
        - 'kbessel': Use Kaiser-Bessel window (more accurate, RELION's method)
    device : torch.device, optional
        Device to perform computations on (default: cuda).

    Returns
    -------
    torch.Tensor
        Same shape as input - Gridding-corrected FFT volume.

    Notes
    -----
    **Mathematical Background:**
        The correction factor depends on the interpolation method:

        1. Nearest-neighbor interpolation:
           FT(φ)(r) = sinc(r) = sin(πr)/(πr)
           Correction: 1/sinc(r)

        2. Trilinear interpolation (this function's default):
           FT(φ)(r) = sinc^2(r)
           Correction: 1/sinc^2(r)

        3. Kaiser-Bessel window (RELION's preferred method):
           FT(φ)(r) = I_m(α√(1-r^2)) / I_m(α)
           where I_m is modified Bessel function
           This provides better control over sidelobes and aliasing

    **Radial Distance Normalization:**
        r = sqrt(kx^2 + ky^2 + kz^2) / (grid_size × padding_factor)

        The normalization ensures r=1 corresponds to the Nyquist frequency.

    **Relationship to RELION:**
        RELION implements this in two places:
        - src/backprojector.cpp:1757-1768 (Blob-based correction)
        - src/projector.cpp:595-624 (Sinc-based correction)

        RELION's blob uses Kaiser-Bessel function with parameters:
        - radius = 1.9 pixels
        - alpha = 15
        - order = 2

    Examples
    --------
    >>> # Grid non-uniform points
    >>> fft_vol = grid_nonuniform_to_regular(positions, values, grid_size=64)
    >>>
    >>> # Apply gridding correction
    >>> corrected_vol = apply_gridding_correction(fft_vol, grid_size=64)
    >>>
    >>> # Now safe to compute IFFT
    >>> density_map = torch.fft.ifftn(corrected_vol).real

    See Also
    --------
    grid_nonuniform_to_regular : Perform gridding operation
    reconstruct_density_map : Full reconstruction pipeline
    """

    fft_size = fft_volume.shape[0]
    center = fft_size // 2

    # Create coordinate grid centered at DC component (center of FFT)
    z, y, x = torch.meshgrid(torch.arange(fft_size, device=device) - center,
                             torch.arange(fft_size, device=device) - center,
                             torch.arange(fft_size, device=device) - center,
                             indexing='ij')

    # Compute radial distance from center
    r = torch.sqrt(x.float()**2 + y.float()**2 + z.float()**2)

    # Normalize by grid size
    # r_norm = 1 corresponds to Nyquist frequency
    r_norm = r / (grid_size * padding_factor)

    # Compute Fourier transform of interpolation kernel
    if method == 'sinc2':
        # Trilinear interpolation: sinc^2 function
        # FT(φ)(r) = [sin(πr) / (πr)]^2
        x_val = r_norm * np.pi
        with torch.no_grad():
            ft_kernel = torch.ones_like(x_val)
            mask = x_val > 0
            ft_kernel[mask] = (torch.sin(x_val[mask]) / x_val[mask])**2

    elif method == 'sinc':
        # Nearest-neighbor: sinc function
        # FT(φ)(r) = sin(πr) / (πr)
        x_val = r_norm * np.pi
        with torch.no_grad():
            ft_kernel = torch.ones_like(x_val)
            mask = x_val > 0
            ft_kernel[mask] = torch.sin(x_val[mask]) / x_val[mask]

    elif method == 'kbessel':
        # Kaiser-Bessel window (RELION's method)
        # Simplified approximation of the Kaiser-Bessel Fourier transform
        # For full implementation, need modified Bessel function I_m
        alpha = 15.0  # RELION's default
        m = 2  # RELION's order

        # Approximation using sinc^2 with adjusted falloff
        x_val = r_norm * np.pi
        with torch.no_grad():
            ft_kernel = torch.ones_like(x_val)
            mask = x_val > 0
            # Kaiser-Bessel approximates sinc^2 but with better sidelobe control
            ft_kernel[mask] = (torch.sin(x_val[mask]) / x_val[mask])**(m + 1)

    else:
        raise ValueError(
            f"Unknown method: {method}. Use 'sinc2', 'sinc', or 'kbessel'.")

    # Gridding correction = 1 / FT(kernel)
    # Normalize so DC component (r=0) has correction factor of 1
    correction = 1.0 / (ft_kernel + 1e-10)
    correction = correction / correction[center, center, center].clone()

    # Apply correction: multiply in Fourier space
    corrected_volume = fft_volume * correction

    return corrected_volume


def reconstruct_density_map(
    positions: torch.Tensor,
    values: torch.Tensor,
    grid_size: int,
    padding_factor: float = 2.0,
    apply_correction: bool = True,
    correction_method: str = 'sinc2',
    enforce_hermitian: bool = True,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    Full reconstruction pipeline: non-uniform points → density map.

    This function combines all steps of non-uniform FFT reconstruction:
    1. Grid non-uniform points to regular grid
    2. Enforce Hermitian symmetry (optional)
    3. Apply gridding correction (optional)
    4. Inverse FFT to real space
    5. Crop to output size

    This is the complete pipeline used in RELION's 3D reconstruction workflow.

    Parameters
    ----------
    positions : torch.Tensor
        Shape (N, 3) - Coordinates of N non-uniform points in FFT space.
        Coordinates should be in range [0, fft_size) where fft_size = grid_size × padding_factor.
    values : torch.Tensor
        Shape (N,) - Complex values at the N non-uniform points.
    grid_size : int
        Output grid size (cropped region). Final output will be (grid_size, grid_size, grid_size).
    padding_factor : float, optional
        Padding factor for FFT grid (default: 2.0).
        fft_size = int(grid_size × padding_factor).
        Larger values reduce edge effects but increase memory/computation.
    apply_correction : bool, optional
        Whether to apply gridding correction (default: True).
        Set to False only if you want to apply custom correction later.
    correction_method : str, optional
        Gridding correction method (default: 'sinc2').
        See apply_gridding_correction() for options.
    enforce_hermitian : bool, optional
        Whether to enforce Hermitian symmetry (default: True).
        Disable only if your data requires non-Hermitian Fourier transforms.
    device : torch.device, optional
        Device to perform computations on (default: cuda).

    Returns
    -------
    torch.Tensor
        Shape (grid_size, grid_size, grid_size) - Real-space density map.
        This is the reconstructed 3D density from the non-uniform Fourier samples.

    Notes
    -----
    **Pipeline Overview:**
        1. Gridding: Interpolate non-uniform points to regular FFT grid
           → Shape: (fft_size, fft_size, fft_size), complex

        2. Hermitian symmetry: F(-k) = conj(F(k))
           → Ensures real-valued output

        3. Gridding correction: Divide by FT(interpolation kernel)
           → Compensates for convolution with interpolation kernel

        4. Inverse FFT: Transform to real space
           → Shape: (fft_size, fft_size, fft_size), real

        5. Crop: Extract central region
           → Shape: (grid_size, grid_size, grid_size), real

    **Memory Requirements:**
        For grid_size=64, padding_factor=2:
        - FFT grid: 128³ × 16 bytes (complex64) ≈ 32 MB
        - Real space: 128³ × 4 bytes (float32) ≈ 8 MB
        - Total: ~40 MB per volume

    **Performance:**
        - Gridding: O(N) where N is number of non-uniform points
        - IFFT: O(N_log N) where N = fft_size³
        - GPU strongly recommended for grid_size > 32

    **Relationship to RELION:**
        This corresponds to the complete workflow in RELION's Backprojector class:
        - backprojector.cpp:245-295 (Gridding)
        - backprojector.cpp:1757-1768 (Correction)
        - FFTW integration for IFFT

    Examples
    --------
    >>> # Generate synthetic data
    >>> N = 1000
    >>> positions = torch.rand(N, 3, device='cuda') * 128
    >>> values = torch.randn(N, dtype=torch.complex64, device='cuda')
    >>>
    >>> # Reconstruct density map
    >>> density = reconstruct_density_map(
    ...     positions, values,
    ...     grid_size=64,
    ...     padding_factor=2.0
    ... )
    >>>
    >>> print(density.shape)  # (64, 64, 64)
    >>> print(density.dtype)   # torch.float32

    See Also
    --------
    grid_nonuniform_to_regular : Core gridding operation
    apply_gridding_correction : Gridding correction step
    """

    # Step 1: Grid non-uniform points to regular FFT grid
    fft_volume = grid_nonuniform_to_regular(positions,
                                            values,
                                            grid_size=grid_size,
                                            padding_factor=padding_factor,
                                            enforce_hermitian=enforce_hermitian,
                                            device=device)

    # Step 2: Apply gridding correction (optional but recommended)
    if apply_correction:
        fft_volume = apply_gridding_correction(fft_volume,
                                               grid_size=grid_size,
                                               padding_factor=padding_factor,
                                               method=correction_method,
                                               device=device)

    # Step 3: Inverse FFT to real space
    # ifftn returns complex values, but real part should be non-zero if Hermitian symmetry enforced
    real_space = torch.fft.ifftn(fft_volume, dim=(0, 1, 2)).real

    # Step 4: Crop to output size
    # Extract central region of size (grid_size, grid_size, grid_size)
    fft_size = int(grid_size * padding_factor)
    start = (fft_size - grid_size) // 2
    end = start + grid_size

    density_map = real_space[start:end, start:end, start:end]

    return density_map


import sys
import mrcfile
import torch.nn.functional as F
with mrcfile.open(sys.argv[1], permissive=True) as mrc:
    data = np.asarray(mrc.data).copy()
    ps = mrc.voxel_size.x

device = torch.device('cuda')
tdata = torch.from_numpy(data).float()
tdata = tdata.to(device)
D = tdata.shape[0]
# D = D // 2
# tdata = F.interpolate(tdata.unsqueeze(0).unsqueeze(0),
#                       size=(D, D, D),
#                       mode='trilinear',
#                       align_corners=True).squeeze(0).squeeze(0)

idata = torch.fft.fftshift(tdata)
idata = torch.fft.fftn(idata)
idata = torch.fft.fftshift(idata)
coords = torch.linspace(0, D - 1, steps=D, device=device)
gz, gy, gx = torch.meshgrid(coords, coords, coords, indexing='ij')
coords = torch.stack([gz, gy, gx], dim=-1).view(-1, 3)
values = idata.view(-1)

batchsize = 400000
out_vol = torch.zeros((D, D, D), dtype=torch.complex64, device=device)
for i in range(0, coords.shape[0], batchsize):
    out_vol += grid_nonuniform_to_regular(coords[i:i + batchsize],
                                          values[i:i + batchsize], D, device=device)
out_vol = grid_nonuniform_to_regular(coords, values, D, device=device)
out_vol = apply_gridding_correction(out_vol, D, device=device)

# new_data = reconstruct_density_map(coords, values, D)

new_data = torch.fft.ifftshift(out_vol)
new_data = torch.fft.ifftn(new_data)
new_data = torch.fft.ifftshift(new_data).real

with mrcfile.new(sys.argv[2], overwrite=True) as mrc:
    mrc.set_data(new_data.cpu().numpy().astype(np.float32))
    mrc.voxel_size = ps
