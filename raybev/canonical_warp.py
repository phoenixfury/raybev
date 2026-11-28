"""Vehicle-specific fisheye -> canonical-camera image warps.

Intrinsics and distortion are normalized by remapping pixels before the model
sees them.  Camera translations are intentionally not synthesized: a 2-D warp
can normalize ray direction, but cannot remove depth-dependent parallax.
"""
import numpy as np

from .geometry import load_cameras

CANONICAL_WARP_VERSION = 'spherical_native_v2'


def _theta_polynomial(theta, coefficients):
    t2 = theta * theta
    k1, k2, k3, k4 = coefficients
    return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))


def fisheye_rays(pixels, intrinsic, distortion):
    """Invert the theta polynomial on [0, pi), preserving rays past 90 deg.

    Unlike a normalized pinhole [x,y,1] ray, a unit spherical ray also
    represents the back hemisphere. Non-invertible pixels are marked invalid.
    """
    theta_limit = np.pi - 1.e-6
    probe = np.linspace(0, theta_limit, 4097)
    t2 = probe * probe
    k1, k2, k3, k4 = distortion
    derivative = 1 + 3*k1*t2 + 5*k2*t2**2 + 7*k3*t2**3 + 9*k4*t2**4
    folds = np.flatnonzero(derivative <= 0)
    if len(folds):
        theta_limit = probe[max(0, int(folds[0]) - 1)]
    homogeneous = np.concatenate((pixels, np.ones((*pixels.shape[:-1], 1))), axis=-1)
    plane = homogeneous @ np.linalg.inv(intrinsic).T
    xy = plane[..., :2] / plane[..., 2:3]
    radius = np.linalg.norm(xy, axis=-1)
    valid = np.isfinite(radius) & (radius <= _theta_polynomial(theta_limit, distortion))
    lo = np.zeros_like(radius)
    hi = np.full_like(radius, theta_limit)
    for _ in range(48):
        mid = (lo + hi) * .5
        below = _theta_polynomial(mid, distortion) < radius
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    theta = (lo + hi) * .5
    scale = np.divide(np.sin(theta), radius, out=np.ones_like(radius), where=radius > 1.e-12)
    rays = np.concatenate((xy * scale[..., None], np.cos(theta)[..., None]), axis=-1)
    return rays, valid


def build_fisheye_maps(source_calibration, canonical_calibration):
    """Return ``{camera: (map_x, map_y)}`` for OpenCV fisheye cameras.

    The output grid is in canonical-camera pixel coordinates and samples the
    corresponding source vehicle image. Canonical and source camera rotations
    are respected. Different optical centers are rejected: translating a
    virtual camera requires depth, which an image-only warp cannot provide.
    """
    source = {camera.name: camera for camera in load_cameras(source_calibration)}
    canonical = {camera.name: camera for camera in load_cameras(canonical_calibration)}
    result = {}
    for name, target in canonical.items():
        src = source[name]
        if not np.allclose(src.T_base_cam[:3, 3], target.T_base_cam[:3, 3], atol=1.e-5, rtol=0):
            raise ValueError(f'{name}: canonical warp cannot change camera translation; '
                             'preserve actual optical centers in the model calibration')
        height, width = target.height, target.width
        u, v = np.meshgrid(np.arange(width, dtype=np.float64),
                           np.arange(height, dtype=np.float64))
        pixels = np.stack((u, v), axis=-1).reshape(-1, 2)
        if (np.allclose(src.distortion,target.distortion,atol=1.e-12,rtol=0) and
                np.allclose(src.T_base_cam[:3,:3],target.T_base_cam[:3,:3],atol=1.e-12,rtol=0)):
            # With the same lens and rotation, cancel the lens transform
            # analytically. This preserves peripheral sensor pixels outside
            # the invertible lens domain and avoids needless resampling error.
            homogeneous=np.column_stack((pixels,np.ones(len(pixels))))
            projected=homogeneous @ (src.intrinsic @ np.linalg.inv(target.intrinsic)).T
            projected=(projected[:,:2]/projected[:,2:3]).reshape(height,width,2).astype(np.float32)
            result[name]=(projected[...,0],projected[...,1])
            continue
        rays, valid = fisheye_rays(pixels, target.intrinsic, target.distortion)
        # Camera transforms map camera coordinates into BASELINK coordinates.
        rays_base = rays @ target.T_base_cam[:3, :3].T
        rays_source = rays_base @ np.linalg.inv(src.T_base_cam[:3, :3]).T
        rho = np.linalg.norm(rays_source[:, :2], axis=-1)
        theta = np.arctan2(rho, rays_source[:, 2])
        radius = _theta_polynomial(theta, src.distortion)
        scale = np.divide(radius, rho, out=np.zeros_like(radius), where=rho > 1.e-12)
        plane = np.concatenate((rays_source[:, :2] * scale[:, None],
                                np.ones((len(rays), 1))), axis=-1)
        projected = (plane @ src.intrinsic.T)[:, :2]
        valid &= np.isfinite(projected).all(axis=-1) & (theta < np.pi - 1.e-6)
        projected[~valid] = -1.e6
        projected = projected.reshape(height, width, 2).astype(np.float32)
        result[name] = (projected[..., 0], projected[..., 1])
    return result
