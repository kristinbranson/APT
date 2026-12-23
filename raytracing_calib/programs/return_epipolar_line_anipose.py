"""Epipolar lines for the prism rig from the anipose calibration (anipose_calibration.pkl).

MATLAB runs this file the same way as return_projected_ray_two_cameras_prism.py (the
ray-tracing version): CalRigNPairwiseCalibratedRayTracing.aniposeComputeEpipolarLine ->
getEPLRayTracing -> pyrunfile. MATLAB supplies user_annotation, PATH, cam_label,
cam_projecting, dividing_col and image_width, and reads back epipolar_line_projecting_cam.

How a line is made:
  1. Each of the four views (primary_virtual, primary_real, secondary_virtual, secondary_real)
     is a pinhole camera with five lens-distortion terms (the OpenCV model). The click is
     back-projected to a 3D ray from the labelled view's camera.
  2. Each view images a pyramid of space. The four pyramids overlap in a block around the
     arena. The line covers the labelled view's depth span: from the nearest to the farthest
     point of that block, measured from the labelled view's camera, plus DEPTH_MARGIN_MM at
     both ends.
  3. That stretch of the ray is projected into the view the line is drawn in. The part that
     lands inside that view's image is returned as NUM_EPIPOLAR_PTS points.

Pixel coordinates are 0-based. "Crop" coordinates are those of the cropped, rotated movies
that APT shows. "Calibration" coordinates are those the anipose cameras were fitted in: the
raw frame, x-flipped for the mirror views. Depths are in mm along the camera's optical axis.

Needs numpy only.
"""
import pickle

import numpy as np

NUM_EPIPOLAR_PTS = 5      # points returned per line
DEPTH_MARGIN_MM = 6.0     # added to both ends of the depth span, for body parts slightly outside the block
# Size of the cropped, rotated movies in px (VIRTUAL_VIEW_SIZE / REAL_VIEW_SIZE in the calibration
# workflow's jobs/old_format/config.py; the raw frame is 1200 px high).
CROP_WIDTH = 1200
CROP_HEIGHT = {'virtual': 1332, 'real': 753}

VIEW_LABELS = ('primary_virtual', 'primary_real', 'secondary_virtual', 'secondary_real')
_PKL_KEY = {'primary_virtual': 'cam0_virt', 'primary_real': 'cam0_real',
            'secondary_virtual': 'cam1_virt', 'secondary_real': 'cam1_real'}


# ---- Cameras ------------------------------------------------------------------------------------

def _rotation_matrix(rvec):
    """Rotation vector (Rodrigues) -> 3x3 rotation matrix."""
    theta = np.linalg.norm(rvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * (kx @ kx)


def _max_radius_sq(dist):
    """Squared normalized radius at which the radial lens model stops growing (inf if never).

    Beyond it the model folds far-off points back towards the image, so they must be dropped.
    """
    k1, k2, _, _, k3 = dist
    # d/dr of r * (1 + k1 r^2 + k2 r^4 + k3 r^6), as a polynomial in q = r^2
    roots = np.roots([7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0])
    positive = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
    return min(positive) if positive else np.inf


def load_cameras(pkl_path):
    """Read the four cameras and IMAGE_MAX from anipose_calibration.pkl."""
    with open(pkl_path, 'rb') as f:
        cal = pickle.load(f)
    cams = {}
    for label, key in _PKL_KEY.items():
        c = cal[key]
        dist = np.zeros(5)
        d = np.asarray(c['dist'], dtype=float).ravel()[:5]
        dist[:d.size] = d
        cams[label] = {'K': np.asarray(c['K'], dtype=float), 'dist': dist,
                       'R': _rotation_matrix(np.asarray(c['rvec'], dtype=float).ravel()),
                       't': np.asarray(c['tvec'], dtype=float).reshape(3, 1),
                       'r2_max': _max_radius_sq(dist)}
    return cams, float(cal['IMAGE_MAX'])


def _project(cam, X):
    """World points (3,N) -> calibration pixels (2,N). NaN where the camera cannot see the point."""
    Xc = cam['R'] @ X + cam['t']
    with np.errstate(divide='ignore', invalid='ignore'):
        x, y = Xc[0] / Xc[2], Xc[1] / Xc[2]
        k1, k2, p1, p2, k3 = cam['dist']
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        K = cam['K']
        uv = np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])
        uv[:, ~((Xc[2] > 0) & (r2 < cam['r2_max']))] = np.nan
    return uv


def _undistort(cam, uv):
    """Calibration pixels (2,N) -> undistorted normalized image coordinates (2,N)."""
    K = cam['K']
    k1, k2, p1, p2, k3 = cam['dist']
    x0, y0 = (uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1]
    x, y = x0.copy(), y0.copy()
    for _ in range(500):
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x_new = (x0 - (2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x))) / radial
        y_new = (y0 - (p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)) / radial
        change = max(np.max(np.abs(x_new - x)), np.max(np.abs(y_new - y)))
        x, y = x_new, y_new
        if change < 1e-15:
            break
    return np.stack([x, y])


def _ray_points(cam, n, depths):
    """World points on the rays through normalized image points n (2,M), at each depth (N,).

    Returns (3, M*N): all depths of the first ray, then of the second, and so on.
    """
    d = np.vstack([n, np.ones((1, n.shape[1]))])
    Xc = (d[:, :, None] * depths[None, None, :]).reshape(3, -1)
    return cam['R'].T @ (Xc - cam['t'])


# ---- Cropped, rotated movie <-> calibration frame -----------------------------------------------

def _crop_offset(label, dividing_col, image_width):
    """The raw-frame column a view's crop is measured from: dividing_col (mirror) or image_width (real)."""
    cam = 0 if label.startswith('primary') else 1
    return float(np.ravel(dividing_col if 'virtual' in label else image_width)[cam])


def crop_to_calib(xy, label, dividing_col, image_width, image_max):
    """Crop coordinates (2,N) -> calibration pixels (2,N)."""
    x = -xy[1] + _crop_offset(label, dividing_col, image_width) - 1.0
    if 'virtual' in label:
        x = image_max - x
    return np.stack([x, xy[0]])


def calib_to_crop(uv, label, dividing_col, image_width, image_max):
    """Calibration pixels (2,N) -> crop coordinates (2,N)."""
    x = image_max - uv[0] if 'virtual' in label else uv[0]
    return np.stack([uv[1], -x + _crop_offset(label, dividing_col, image_width) - 1.0])


def image_limits(label):
    """(xmin, xmax, ymin, ymax) of a view's cropped movie, in crop coordinates."""
    return 0.0, CROP_WIDTH - 1.0, 0.0, CROP_HEIGHT['virtual' if 'virtual' in label else 'real'] - 1.0


def _inside(p, limits):
    """Which points (2,N) lie inside limits = (xmin, xmax, ymin, ymax). NaN counts as outside."""
    with np.errstate(invalid='ignore'):
        return (p[0] >= limits[0]) & (p[0] <= limits[1]) & (p[1] >= limits[2]) & (p[1] <= limits[3])


# ---- Depth span of a view -----------------------------------------------------------------------

def depth_span(cams, image_max, label, dividing_col, image_width, grid=25, step=0.25):
    """(near, far) depth, in mm from this view's camera, of the block that all four views image."""
    conv = (dividing_col, image_width, image_max)

    # centre of the scene: the point closest to the four rays through the image centres
    A, b = np.zeros((3, 3)), np.zeros(3)
    for other in VIEW_LABELS:
        cam = cams[other]
        x0, x1, y0, y1 = image_limits(other)
        centre_px = np.array([[(x0 + x1) / 2.0], [(y0 + y1) / 2.0]])
        d = cam['R'].T @ np.vstack([_undistort(cam, crop_to_calib(centre_px, other, *conv)), [[1.0]]])
        d /= np.linalg.norm(d)
        perp = np.eye(3) - d @ d.T
        A += perp
        b += (perp @ (-cam['R'].T @ cam['t'])).ravel()
    scene_centre = np.linalg.solve(A, b).reshape(3, 1)

    # rays from a grid of this view's pixels; keep the points that the other three views image too
    cam = cams[label]
    z = float((cam['R'] @ scene_centre + cam['t'])[2, 0])
    x0, x1, y0, y1 = image_limits(label)
    gx, gy = np.meshgrid(np.linspace(x0, x1, grid), np.linspace(y0, y1, grid))
    n = _undistort(cam, crop_to_calib(np.stack([gx.ravel(), gy.ravel()]), label, *conv))
    for window in (0.25, 0.5, 0.9):       # search z*(1 - window) .. z*(1 + window); widen if the block reaches an end
        depths = np.arange((1.0 - window) * z, (1.0 + window) * z, step)
        X = _ray_points(cam, n, depths)
        seen = np.ones(X.shape[1], dtype=bool)
        for other in VIEW_LABELS:
            if other != label:
                seen &= _inside(calib_to_crop(_project(cams[other], X), other, *conv), image_limits(other))
        if not seen.any():
            continue
        d = np.tile(depths, n.shape[1])[seen]
        if d.min() > depths[0] and d.max() < depths[-1]:
            return d.min(), d.max()
    raise ValueError('could not find the volume that all four views image (view %s)' % label)


# ---- Epipolar line ------------------------------------------------------------------------------

def get_epipolar_line(pkl_path, xy, cam_label, cam_projecting, dividing_col, image_width, step=0.01):
    """Epipolar line of a click, in the crop coordinates of the view it is drawn in.

    xy            : click (x, y) in the labelled view's crop.
    cam_label     : labelled view; cam_projecting: view the line is drawn in.
    dividing_col  : per camera, last raw column of the mirror-view crop.
    image_width   : per camera, last raw column of the real-view crop + 1.
    Returns (2, NUM_EPIPOLAR_PTS): points spread evenly, in depth, over the part of the depth
    span that lands inside the drawn view's image. All NaN if no part of it does.
    """
    cams, image_max = load_cameras(pkl_path)
    conv = (dividing_col, image_width, image_max)
    cam_a, cam_b = cams[cam_label], cams[cam_projecting]
    n = _undistort(cam_a, crop_to_calib(np.asarray(xy, dtype=float).reshape(2, 1), cam_label, *conv))

    def draw(depths):
        return calib_to_crop(_project(cam_b, _ray_points(cam_a, n, depths)), cam_projecting, *conv)

    near, far = depth_span(cams, image_max, cam_label, dividing_col, image_width)
    depths = np.arange(near - DEPTH_MARGIN_MM, far + DEPTH_MARGIN_MM + step / 2.0, step)
    inside = _inside(draw(depths), image_limits(cam_projecting))
    if not inside.any():
        return np.full((2, NUM_EPIPOLAR_PTS), np.nan)
    # longest unbroken stretch of the span that is inside the image
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0])).reshape(-1, 2)
    first, stop = edges[np.argmax(edges[:, 1] - edges[:, 0])]
    return draw(np.linspace(depths[first], depths[stop - 1], NUM_EPIPOLAR_PTS))


# ---- Run by MATLAB's pyrunfile (matlab/user/getEPLRayTracing.m) ---------------------------------
# MATLAB supplies user_annotation (the click, 0-based), PATH (anipose_calibration.pkl), cam_label,
# cam_projecting, dividing_col and image_width, and reads back epipolar_line_projecting_cam
# (2 x NUM_EPIPOLAR_PTS, 0-based).
if 'user_annotation' in globals():
    def _vector(v):
        return np.asarray(v, dtype=float).ravel()

    epipolar_line_projecting_cam = get_epipolar_line(
        str(PATH), _vector(user_annotation)[:2], str(cam_label), str(cam_projecting),
        _vector(dividing_col), _vector(image_width))
