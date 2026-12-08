"""Optical tactile readout for one module's TPU tile skin.

Every tile is a taxel and carries one cone marker, so a module gives you,
cheapest first:

* ``indentation``   (n,)    how far each tile is pushed in [m] (from qpos)
* ``displacement``  (n, 3)  tile displacement in its station's frame [m]
* ``marker_pixels`` (n, 2)  cone tips projected into one of the two internal
                            fisheye cameras ("ring" or "pod"), TacTip-style
* ``marker_image``  (H, W)  synthetic camera image: white dots on black,
                            dots grow as markers approach the lens
* ``render``        (H, W, 3) real MuJoCo render from an internal camera,
                            markers only (pinhole lens)
* ``contact_forces`` (n,)   ground-truth normal contact force per tile [N]

Bending moves the markers too (the stations carry the tiles, and the ring
camera sees the far end move), just as on the robot. Subtract a baseline
taken at the same motor pose before reading contact.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .builder import G_MARKER, SkinLayout
from .config import TactileCameraConfig


# --------------------------------------------------------------------------
# Pure-numpy camera maths (also used by the offline tests)
# --------------------------------------------------------------------------
def project_points(p_cam: np.ndarray, width: int, height: int, projection: str,
                   fovy_deg: float = 120.0, fisheye_fov_deg: float = 220.0):
    """Project camera-frame points (MuJoCo convention: camera looks along -z,
    +y is image up) to pixel coordinates. Returns (uv, visible, distance)."""
    x, y, z = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    dist = np.linalg.norm(p_cam, axis=1)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    if projection == "fisheye":            # equidistant: r = f * theta
        theta = np.arccos(np.clip(-z / np.maximum(dist, 1e-12), -1.0, 1.0))
        half = math.radians(fisheye_fov_deg) / 2.0
        f = (min(width, height) / 2.0) / half
        r = f * theta
        ang = np.arctan2(y, x)
        u, v = cx + r * np.cos(ang), cy - r * np.sin(ang)
        visible = theta <= half
    elif projection == "pinhole":
        depth = -z
        f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        safe = np.where(depth > 1e-9, depth, 1.0)
        u, v = cx + f * x / safe, cy - f * y / safe
        visible = (depth > 1e-9) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    else:
        raise ValueError(f"unknown projection {projection!r}")
    return np.stack([u, v], axis=1), visible, dist


def splat_dots(uv: np.ndarray, radii: np.ndarray, width: int, height: int) -> np.ndarray:
    """Render Gaussian dots (radius ~ 1 sigma, in px) into a uint8 image."""
    img = np.zeros((height, width), dtype=np.float32)
    for (u, v), s in zip(uv, radii):
        w = int(math.ceil(3 * s)) + 1
        u0, u1 = max(0, int(u) - w), min(width, int(u) + w + 2)
        v0, v1 = max(0, int(v) - w), min(height, int(v) + w + 2)
        if u0 >= u1 or v0 >= v1:
            continue
        yy, xx = np.mgrid[v0:v1, u0:u1]
        g = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2.0 * s * s))
        img[v0:v1, u0:u1] = np.maximum(img[v0:v1, u0:u1], g)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------
class TactileModule:
    """Readout for one sensorised module, bound to a compiled MjModel."""

    def __init__(self, model, skin: SkinLayout, cam: TactileCameraConfig):
        import mujoco
        self._mj = mujoco
        self.layout = skin
        self.cam_cfg = cam

        def jid(name):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if i < 0:
                raise KeyError(name)
            return i

        def oid(kind, name):
            i = mujoco.mj_name2id(model, kind, name)
            if i < 0:
                raise KeyError(name)
            return i

        jids = np.array([[jid(n) for n in node] for node in skin.node_joints])
        self.qadr = model.jnt_qposadr[jids]          # (n, n_dof)
        self.dadr = model.jnt_dofadr[jids]
        self.axes = skin.dof_axes                     # (n, n_dof, 3)
        self.marker_ids = np.array([oid(mujoco.mjtObj.mjOBJ_GEOM, g) for g in skin.marker_geoms])
        self.node_geom_ids = np.array([oid(mujoco.mjtObj.mjOBJ_GEOM, g) for g in skin.node_geoms])
        self.node_body_ids = np.array([oid(mujoco.mjtObj.mjOBJ_BODY, b) for b in skin.node_bodies])
        self.cam_ids = {k: oid(mujoco.mjtObj.mjOBJ_CAMERA, v) for k, v in skin.cameras.items()}
        self.cam_id = self.cam_ids["ring"]
        self.body_id = oid(mujoco.mjtObj.mjOBJ_BODY, skin.module_body)
        self._geom_to_node = {int(g): n for n, g in enumerate(self.node_geom_ids)}
        # marker distance to each lens at rest, for dot size scaling
        self.rest_dist = {k: np.linalg.norm(skin.marker_rest_pos - p, axis=1)
                          for k, p in skin.camera_pos.items()}
        self._f6 = np.zeros(6)

    @property
    def cameras(self):
        return tuple(self.cam_ids)

    # ---- cheap state-based signals --------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.marker_ids)

    def raw(self, data) -> np.ndarray:
        """Node joint positions, (n, n_dof): radial (+out) [, shear1, shear2]."""
        return data.qpos[self.qadr].copy()

    def indentation(self, data) -> np.ndarray:
        """Inward node displacement [m], >= 0."""
        return np.clip(-data.qpos[self.qadr[:, 0]], 0.0, None)

    def displacement(self, data) -> np.ndarray:
        """Tile displacement vectors, (n, 3), in the frame of the station each
        tile rides on (equal to the module frame when straight)."""
        return np.einsum("nd,ndk->nk", data.qpos[self.qadr], self.axes)

    def node_velocity(self, data) -> np.ndarray:
        return data.qvel[self.dadr].copy()

    # ---- camera-based signals ---------------------------------------------
    def marker_world(self, data) -> np.ndarray:
        return data.geom_xpos[self.marker_ids].copy()

    def marker_camera(self, data, camera: str = "ring") -> np.ndarray:
        """Marker positions in an internal camera's frame (camera looks -z)."""
        cid = self.cam_ids[camera]
        R = data.cam_xmat[cid].reshape(3, 3)
        return (self.marker_world(data) - data.cam_xpos[cid]) @ R

    def marker_pixels(self, data, camera: str = "ring", width: Optional[int] = None,
                      height: Optional[int] = None,
                      projection: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cam_cfg
        uv, vis, _ = project_points(self.marker_camera(data, camera), width or c.width,
                                    height or c.height, projection or c.projection,
                                    c.fovy_deg, c.fisheye_fov_deg)
        return uv, vis

    def marker_image(self, data, camera: str = "ring", width: Optional[int] = None,
                     height: Optional[int] = None, projection: Optional[str] = None,
                     dot_radius_px: Optional[float] = None) -> np.ndarray:
        c = self.cam_cfg
        W, H = width or c.width, height or c.height
        uv, vis, dist = project_points(self.marker_camera(data, camera), W, H,
                                       projection or c.projection, c.fovy_deg,
                                       c.fisheye_fov_deg)
        r = (dot_radius_px or c.dot_radius_px) * self.rest_dist[camera] / np.maximum(dist, 1e-6)
        return splat_dots(uv[vis], r[vis], W, H)

    def marker_images(self, data, **kw):
        """{"ring": image, "pod": image}"""
        return {k: self.marker_image(data, camera=k, **kw) for k in self.cam_ids}

    def render(self, renderer, data, camera: str = "ring", show_skin: bool = False) -> np.ndarray:
        """MuJoCo render from an internal camera: markers only, black
        background, like a real TacTip frame. `renderer` is a
        mujoco.Renderer sized to taste. MuJoCo renders pinhole only."""
        mj = self._mj
        opt = mj.MjvOption()
        opt.geomgroup[:] = 0
        opt.geomgroup[G_MARKER] = 1
        if show_skin:
            opt.geomgroup[1] = 1
        opt.sitegroup[:] = 0
        opt.tendongroup[:] = 0
        renderer.update_scene(data, camera=self.cam_ids[camera], scene_option=opt)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SKYBOX] = 0
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
        return renderer.render()

    # ---- ground truth ------------------------------------------------------
    def contact_forces(self, model, data) -> np.ndarray:
        """Normal contact force on each tile from the outside world [N]."""
        out = np.zeros(self.n_nodes)
        for i in range(data.ncon):
            con = data.contact[i]
            node = self._geom_to_node.get(int(con.geom1))
            if node is None:
                node = self._geom_to_node.get(int(con.geom2))
            if node is None:
                continue
            self._mj.mj_contactForce(model, data, i, self._f6)
            out[node] += abs(self._f6[0])
        return out

    def contact_location(self, model, data, threshold: float = 0.05):
        """Force-weighted contact centroid (rest positions, module frame), or None."""
        f = self.contact_forces(model, data)
        if f.sum() < threshold:
            return None
        return (f[:, None] * self.layout.rest_pos).sum(0) / f.sum()
