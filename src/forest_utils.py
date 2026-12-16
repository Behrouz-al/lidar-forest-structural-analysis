"""
forest_utils.py - shared helpers for the LiDAR-in-forestry exercise (Part 1, pure Python)

Used by:
    01_single_tree.py          (one extracted tree: voxels, trunk/crown split, 6 parameters)
    02_forest_segmentation.py  (whole forest: CSF, outliers, cut-pursuit, 3 trees, height map)

Conventions
-----------
* All processing is done in LOCAL coordinates (original XYZ minus the cloud minimum).
  This avoids float precision problems with UTM-sized numbers and makes plots readable.
* "h" always means height above the local ground level (z - z0).
"""
from __future__ import annotations

import os
import numpy as np
import laspy
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.distance import pdist
from scipy.optimize import least_squares
from skimage.filters import threshold_otsu

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": False,
})

C_TRUNK, C_CROWN = "#8b5a2b", "#2e8b57"


# =============================================================================
# I/O
# =============================================================================
def read_las_xyz(path: str) -> np.ndarray:
    """Read a LAS/LAZ file -> (N,3) float64 array of REAL-WORLD (scaled) XYZ."""
    las = laspy.read(path)
    return np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).astype(np.float64)


def write_las(path: str, xyz: np.ndarray, extra: dict | None = None) -> None:
    """Write points (+ optional per-point scalar fields, e.g. tree_id) to LAS so CloudCompare can open them."""
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.offsets = xyz.min(axis=0)
    hdr.scales = np.array([0.001, 0.001, 0.001])
    for name, arr in (extra or {}).items():
        hdr.add_extra_dim(laspy.ExtraBytesParams(name=name, type=arr.dtype))
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for name, arr in (extra or {}).items():
        las[name] = arr
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    las.write(path)


def savefig(fig, outdir: str, name: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, name)
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    print(f"   [figure] {p}")
    return p


# =============================================================================
# Cleaning
# =============================================================================
def sor(xyz: np.ndarray, k: int = 16, std_ratio: float = 3.0):
    """
    Robust statistical outlier removal.
    Works on log(mean distance to k neighbours) with median/MAD instead of mean/std,
    so legitimately sparse parts (tree tops, thin branches) are not mistaken for noise.
    Returns keep_mask, mean_knn_distance, distance_threshold.
    """
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=k + 1, workers=-1)
    md = d[:, 1:].mean(axis=1)
    lm = np.log(np.maximum(md, 1e-9))
    med = np.median(lm)
    mad = 1.4826 * np.median(np.abs(lm - med)) + 1e-12
    thr = float(np.exp(med + std_ratio * mad))
    return md <= thr, md, thr


# =============================================================================
# Voxelisation
# =============================================================================
def voxelize(xyz: np.ndarray, voxel: float) -> dict:
    """
    Voxel-grid the cloud.
      ijk      integer voxel indices of the occupied voxels
      centers  REAL-WORLD voxel centres  = origin + (ijk + 0.5) * voxel     <- the "scaling" step
      centroids mean of the points that fall in each voxel (classic voxel-grid downsampling)
      counts   number of points per voxel
    """
    origin = xyz.min(axis=0)
    ijk = np.floor((xyz - origin) / voxel).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    ukey, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    uijk = ijk[first]
    centers = origin + (uijk + 0.5) * voxel
    centroids = np.column_stack([np.bincount(inv, weights=xyz[:, k], minlength=len(ukey)) for k in range(3)]) / cnt[:, None]
    return dict(origin=origin, voxel=float(voxel), ijk=uijk, centers=centers, centroids=centroids,
                counts=cnt, point_voxel=inv, dims=dims)


# =============================================================================
# Crown / trunk separation
# =============================================================================
def width_profile(xyz: np.ndarray, z0: float, step: float = 0.25):
    """Horizontal width of the tree in slices of `step` metres (width = 2 x 90th-percentile radius)."""
    h = xyz[:, 2] - z0
    edges = np.arange(0.0, h.max() + step, step)
    mid = 0.5 * (edges[:-1] + edges[1:])
    w = np.full(len(mid), np.nan)
    for i in range(len(mid)):
        m = (h >= edges[i]) & (h < edges[i + 1])
        if m.sum() >= 8:
            xy = xyz[m, :2]
            w[i] = 2 * np.percentile(np.hypot(*(xy - np.median(xy, axis=0)).T), 90)
    ok = np.isfinite(w)
    w_filled = np.interp(mid, mid[ok], w[ok])
    return edges, mid, w_filled


def crown_base_split(xyz: np.ndarray, z0: float, method: str = "width_jump", step: float = 0.25,
                     persist: int = 3, clear: float = 0.3, jump_factor: float = 3.0):
    """
    Return (split_height_above_ground, info).

    method="otsu_z"      Otsu threshold on the height values (the baseline suggested in the exercise).
    method="width_jump"  Automatic, profile based: the trunk is a thin column, the crown starts where the
                         horizontal width of the slices jumps well above the trunk width and stays there.
                         Much more robust than Otsu on raw heights, because Otsu only splits the point
                         MASS in two halves and knows nothing about the shape of the tree.
    """
    h = xyz[:, 2] - z0
    info = {"method": method}
    if method == "otsu_z":
        thr = float(threshold_otsu(h))
        info["threshold"] = thr
        return thr, info

    edges, mid, w = width_profile(xyz, z0, step)
    i0 = int(np.searchsorted(mid, clear))
    ref = np.median(w[i0:i0 + 4])                       # trunk width = lowest clean slices
    w_thr = max(jump_factor * ref, ref + 0.5)
    wide = w > w_thr
    split_i = next((i for i in range(i0, len(mid) - persist + 1) if wide[i:i + persist].all()), None)
    info.update(profile_h=mid, profile_w=w, w_thr=float(w_thr), w_trunk=float(ref))
    if split_i is None:                                 # no clear trunk found -> fall back to Otsu
        info["fallback"] = "otsu_z"
        thr = float(threshold_otsu(h))
        info["threshold"] = thr
        return thr, info
    info["threshold"] = float(edges[split_i])
    return float(edges[split_i]), info


# =============================================================================
# Tree parameters
# =============================================================================
def _circle_3pts(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    A = 2 * np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]])
    b = np.array([x2**2 - x1**2 + y2**2 - y1**2, x3**2 - x1**2 + y3**2 - y1**2])
    if abs(np.linalg.det(A)) < 1e-12:
        return None
    c = np.linalg.solve(A, b)
    return c[0], c[1], float(np.hypot(x1 - c[0], y1 - c[1]))


def fit_circle(xy: np.ndarray):
    """Algebraic (Kasa) fit, refined by robust geometric least squares. Returns (xc, yc, r)."""
    x, y = xy[:, 0], xy[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    c, *_ = np.linalg.lstsq(A, x**2 + y**2, rcond=None)
    r0 = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-12))
    res = least_squares(lambda p: np.hypot(x - p[0], y - p[1]) - p[2], [c[0], c[1], r0],
                        loss="soft_l1", f_scale=0.02)
    return res.x


def estimate_dbh(pts: np.ndarray, z0: float, breast_h: float = 1.3, half: float = 0.10,
                 tol: float = 0.02, iters: int = 500, seed: int = 0):
    """DBH from a horizontal slab at breast height: RANSAC circle + least-squares refinement."""
    h = pts[:, 2] - z0
    sl = pts[(h >= breast_h - half) & (h <= breast_h + half), :2]
    det = dict(slice_xy=sl, circle=None, inliers=None)
    if len(sl) < 15:
        return np.nan, det
    rng = np.random.default_rng(seed)
    best, best_n, best_in = None, 0, None
    for _ in range(iters):
        c = _circle_3pts(sl[rng.choice(len(sl), 3, replace=False)])
        if c is None or not (0.03 < c[2] < 0.6):                 # trunk diameter 6 cm ... 120 cm
            continue
        inl = np.abs(np.hypot(sl[:, 0] - c[0], sl[:, 1] - c[1]) - c[2]) < tol
        if inl.sum() > best_n:
            best, best_n, best_in = c, int(inl.sum()), inl
    if best is None or best_n < 10:
        return np.nan, det
    ang = np.sort(np.arctan2(sl[best_in, 1] - best[1], sl[best_in, 0] - best[0]))
    max_gap = max(np.max(np.diff(ang)), 2 * np.pi - (ang[-1] - ang[0]))
    if max_gap > 1.5 * np.pi:                                     # inliers cover < 90 deg of the circle: not a trunk
        return np.nan, det
    xc, yc, r = fit_circle(sl[best_in])
    det.update(circle=(xc, yc, r), inliers=best_in)
    return float(2 * r), det


def crown_extent(xy: np.ndarray) -> dict:
    ex, ey = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    hull = ConvexHull(xy)
    return dict(ext_x=float(ex), ext_y=float(ey), hull=hull, hull_area=float(hull.volume),
                d_equiv=float(2 * np.sqrt(hull.volume / np.pi)), feret=float(pdist(xy[hull.vertices]).max()))


def compute_tree_metrics(pts: np.ndarray, z0: float | None = None, voxel: float = 0.05,
                         method: str = "width_jump", breast_h: float = 1.3, clear: float = 0.3):
    """
    pts : (N,3) points of ONE tree (local coordinates, cleaned, NOT voxelised)
    z0  : ground elevation under the tree (default: 0.5th percentile of z)
    Returns (metrics: dict, details: dict for plotting).

    Parameters
      TH_m           tree height                         = max(z) - ground
      CBH_m          crown base height                   = height of the trunk/crown split
      CW_mean_m      crown width, mean of the E-W and N-S extents of the crown points
      CW_feret_m     crown width, maximum Feret diameter of the crown's 2-D convex hull
      CW_equiv_m     crown width, diameter of the circle with the same area as the 2-D hull
      DBH_cm         diameter at breast height (1.3 m), circle fitted to the trunk slab
      V_crown_hull   crown volume from the 3-D convex hull of the crown points (envelope, upper bound)
      V_canopy_voxel canopy volume = (number of occupied crown voxels) x voxel^3
      V_base_voxel   volume of the stem/base below the crown base = occupied voxels near the stem axis x voxel^3
    """
    if z0 is None:
        z0 = float(np.percentile(pts[:, 2], 0.5))
    h = pts[:, 2] - z0
    vox = voxelize(pts, voxel)
    ctr = vox["centers"]
    cbh, sinfo = crown_base_split(ctr, z0, method, clear=clear)
    is_crown_v = (ctr[:, 2] - z0) >= cbh
    is_crown_p = h >= cbh
    # stem/base voxels: below the crown base, above the ground-clutter zone and close to the stem axis
    # (so leftover ground points / shrubs that were cropped together with the tree do not inflate the base volume)
    _, wmid, wprof = width_profile(ctr, z0)
    i0 = int(np.searchsorted(wmid, clear))
    w_ref = float(np.median(wprof[i0:i0 + 4]))
    cand = (~is_crown_v) & ((ctr[:, 2] - z0) >= clear)
    axis_xy = np.median(ctr[cand, :2], axis=0) if cand.any() else ctr[:, :2].mean(0)
    is_trunk_v = cand & (np.hypot(*(ctr[:, :2] - axis_xy).T) <= max(2 * w_ref, 0.3))
    crown_p = pts[is_crown_p]

    ce = crown_extent(crown_p[:, :2]) if len(crown_p) >= 4 else None
    dbh, ddet = estimate_dbh(pts, z0, breast_h)
    hull3 = ConvexHull(crown_p) if len(crown_p) >= 5 else None

    m = dict(
        method=sinfo.get("fallback", method),
        voxel_m=voxel, n_points=len(pts), n_voxels=len(ctr),
        TH_m=float(h.max()), CBH_m=float(cbh), crown_length_m=float(h.max() - cbh),
        CW_mean_m=float(0.5 * (ce["ext_x"] + ce["ext_y"])) if ce else np.nan,
        CW_ew_m=ce["ext_x"] if ce else np.nan, CW_ns_m=ce["ext_y"] if ce else np.nan,
        CW_feret_m=ce["feret"] if ce else np.nan, CW_equiv_m=ce["d_equiv"] if ce else np.nan,
        DBH_cm=100 * dbh if np.isfinite(dbh) else np.nan,
        V_crown_hull_m3=float(hull3.volume) if hull3 else np.nan,
        V_canopy_voxel_m3=float(is_crown_v.sum() * voxel**3),
        V_base_voxel_m3=float(is_trunk_v.sum() * voxel**3),
    )
    det = dict(pts=pts, z0=z0, vox=vox, split=sinfo, cbh=cbh, crown_mask_pts=is_crown_p,
               crown_mask_vox=is_crown_v, trunk_mask_vox=is_trunk_v, extent=ce, hull3=hull3, dbh=ddet, breast_h=breast_h)
    return m, det


# =============================================================================
# Plot helpers
# =============================================================================
def sub(n: int, maxn: int = 40000, seed: int = 0):
    return np.arange(n) if n <= maxn else np.sort(np.random.default_rng(seed).choice(n, maxn, replace=False))


def true_scale_3d(ax, xyz):
    mn, mx = xyz.min(0), xyz.max(0)
    ax.set_xlim(mn[0], mx[0]); ax.set_ylim(mn[1], mx[1]); ax.set_zlim(mn[2], mx[2])
    ax.set_box_aspect(tuple(np.maximum(mx - mn, 1e-3)))


def scatter3d(ax, xyz, c, cmap="viridis", s=1.0, vmin=None, vmax=None, maxn=40000):
    i = sub(len(xyz), maxn)
    return ax.scatter(xyz[i, 0], xyz[i, 1], xyz[i, 2], c=np.asarray(c)[i] if not isinstance(c, str) else c,
                      cmap=cmap, s=s, vmin=vmin, vmax=vmax, linewidths=0)


def plot_tree_overview(det: dict, met: dict, title: str, outdir: str, name: str) -> str:
    """One report-ready figure per tree: split, side view with dimensions, crown footprint, DBH fit, hull, table."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Circle, Polygon
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    z0, cbh = det["z0"], det["cbh"]
    P = det["pts"].copy(); xy0 = P[:, :2].min(0)
    P[:, :2] -= xy0; P[:, 2] -= z0
    ctr = det["vox"]["centers"].copy(); ctr[:, :2] -= xy0; ctr[:, 2] -= z0
    cm, cv = det["crown_mask_pts"], det["crown_mask_vox"]
    ce = det["extent"]

    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(2, 3, figure=fig, wspace=0.25, hspace=0.3)

    # (1) 3-D voxels coloured by trunk / crown
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    tv = det["trunk_mask_vox"]
    ax.scatter(*ctr[tv].T, s=2, c=C_TRUNK, label="trunk voxels", linewidths=0)
    i = sub(cv.sum(), 30000)
    ax.scatter(*ctr[cv][i].T, s=2, c=C_CROWN, label="crown voxels", linewidths=0)
    true_scale_3d(ax, ctr[tv | cv]); ax.legend(loc="upper left", markerscale=4, frameon=False)
    ax.set_title("Voxel centres: trunk vs crown"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("height (m)")

    # (2) side view with dimensions
    ax = fig.add_subplot(gs[0, 1])
    i = sub(len(P), 60000)
    ax.scatter(P[i, 0], P[i, 2], s=0.6, c=np.where(cm[i], C_CROWN, C_TRUNK), linewidths=0)
    ax.axhline(met["TH_m"], c="r", ls="--", lw=1); ax.text(P[:, 0].min(), met["TH_m"], f" TH = {met['TH_m']:.2f} m", va="bottom", color="r")
    ax.axhline(cbh, c="b", ls="--", lw=1); ax.text(P[:, 0].min(), cbh, f" CBH = {cbh:.2f} m", va="bottom", color="b")
    ax.axhline(det["breast_h"], c="darkorange", ls=":", lw=1); ax.text(P[:, 0].min(), det["breast_h"], " 1.3 m (DBH)", va="bottom", color="darkorange")
    if ce is not None:
        cx = P[cm]; zc = cx[np.argmax(np.hypot(*(cx[:, :2] - cx[:, :2].mean(0)).T)), 2]
        ax.annotate("", xy=(cx[:, 0].min(), zc), xytext=(cx[:, 0].max(), zc), arrowprops=dict(arrowstyle="<->", color="k"))
        ax.text(cx[:, 0].mean(), zc, f"CW = {met['CW_mean_m']:.2f} m", ha="center", va="bottom", backgroundcolor="w")
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("height above ground (m)"); ax.set_title("Side view (true scale)")

    # (3) crown footprint
    ax = fig.add_subplot(gs[0, 2])
    if ce is not None:
        cp = P[cm]; i = sub(len(cp), 40000)
        sc = ax.scatter(cp[i, 0], cp[i, 1], c=cp[i, 2], s=0.6, cmap="viridis", linewidths=0)
        plt.colorbar(sc, ax=ax, label="height (m)", fraction=0.046)
        hv = cp[:, :2][ce["hull"].vertices]; ax.add_patch(Polygon(hv, fill=False, ec="r", lw=1.5, label="2-D convex hull"))
        x0, y0 = cp[:, 0].min(), cp[:, 1].min()
        ax.add_patch(plt.Rectangle((x0, y0), ce["ext_x"], ce["ext_y"], fill=False, ec="k", ls="--", label=f"E-W {ce['ext_x']:.2f} m x N-S {ce['ext_y']:.2f} m"))
        ax.add_patch(Circle(hv.mean(0), met["CW_equiv_m"] / 2, fill=False, ec="b", ls=":", label=f"equiv. circle d = {met['CW_equiv_m']:.2f} m"))
        ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
    ax.set_aspect("equal"); ax.set_title("Crown footprint (top view)"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")

    # (4) DBH slab
    ax = fig.add_subplot(gs[1, 0])
    d = det["dbh"]; sl = d["slice_xy"] - xy0
    ax.scatter(sl[:, 0], sl[:, 1], s=4, c="gray", label=f"slab points (n={len(sl)})")
    if d["circle"] is not None:
        xc, yc, r = d["circle"]; xc -= xy0[0]; yc -= xy0[1]
        ax.scatter(sl[d["inliers"], 0], sl[d["inliers"], 1], s=6, c="k", label="RANSAC inliers")
        ax.add_patch(Circle((xc, yc), r, fill=False, ec="r", lw=1.5, label=f"fit: DBH = {2 * r * 100:.1f} cm"))
        ax.set_xlim(xc - 3 * r, xc + 3 * r); ax.set_ylim(yc - 3 * r, yc + 3 * r)
    else:
        ax.text(0.5, 0.5, "no reliable trunk circle\n(too few points at 1.3 m)", transform=ax.transAxes, ha="center")
    ax.set_aspect("equal"); ax.legend(fontsize=7); ax.set_title("DBH: circle fit on the 1.2-1.4 m slab"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")

    # (5) 3-D crown hull
    ax = fig.add_subplot(gs[1, 1], projection="3d")
    ax.scatter(*ctr[tv].T, s=2, c=C_TRUNK, linewidths=0)
    if det["hull3"] is not None:
        cp3 = P[cm]; tris = cp3[det["hull3"].simplices]
        ax.add_collection3d(Poly3DCollection(tris, alpha=0.25, facecolor=C_CROWN, edgecolor="k", linewidths=0.2))
        i = sub(len(cp3), 8000); ax.scatter(*cp3[i].T, s=0.5, c="darkgreen", linewidths=0)
    true_scale_3d(ax, P); ax.set_title(f"Crown convex hull  V = {met['V_crown_hull_m3']:.1f} m³")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("height (m)")

    # (6) table
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    rows = [("Tree height  TH", f"{met['TH_m']:.2f} m"), ("Crown base height  CBH", f"{met['CBH_m']:.2f} m"),
            ("Crown length", f"{met['crown_length_m']:.2f} m"), ("Crown width (mean E-W/N-S)", f"{met['CW_mean_m']:.2f} m"),
            ("Crown width (max Feret)", f"{met['CW_feret_m']:.2f} m"), ("Crown width (equiv. circle)", f"{met['CW_equiv_m']:.2f} m"),
            ("DBH", f"{met['DBH_cm']:.1f} cm"), ("Crown volume (convex hull)", f"{met['V_crown_hull_m3']:.2f} m³"),
            ("Canopy volume (voxels)", f"{met['V_canopy_voxel_m3']:.2f} m³"), ("Base volume (voxels, below CBH)", f"{met['V_base_voxel_m3']:.3f} m³"),
            ("Voxel size", f"{met['voxel_m'] * 100:.0f} cm"), ("Split method", str(met["method"]))]
    ax.text(0, 1, "\n".join(f"{a:<34}{b:>12}" for a, b in rows), family="monospace", va="top", fontsize=9)
    ax.set_title("Extracted parameters")
    fig.suptitle(title, fontsize=13, y=0.97)
    return savefig(fig, outdir, name)
