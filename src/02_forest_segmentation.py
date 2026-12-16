#!/usr/bin/env python3
"""
02_forest_segmentation.py - Part 1B: the whole forest

Pipeline
  1. load, (optional crop), light voxel pre-downsampling (keeps centroids, so detail is preserved)
  2. CSF ground filtering (+ parameter comparison)         -> ground / non-ground
  3. DTM from ground points -> height above ground (hag)
  4. robust outlier removal on the non-ground cloud (+ parameter comparison)
  5. cut-pursuit segmentation on a kNN graph, lambda sweep -> choose lambda
     (+ CHM-watershed as an independent baseline / cross-check)
  6. rank the segments, pick the 3 best trees, compute the 6 parameters on full-resolution points
  7. average height of the 3 trees, height maps with colour bars
All figures / tables / LAS files are written to --outdir.

Usage
  python 02_forest_segmentation.py --input KNTU_Data.las
  python 02_forest_segmentation.py --input KNTU_Data.las --lam 2.0 --trees 12,40,57     # after you looked at the figures
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree, ConvexHull
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import gaussian_filter
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
import forest_utils as fu


# =============================================================================
# Ground filtering / DTM
# =============================================================================
def run_csf(xyz, res=1.0, rigid=2, thr=0.5, iters=500, slope=False, time_step=0.65):
    """Cloth Simulation Filter. Returns boolean mask 'is_ground'."""
    try:
        import CSF
    except ImportError:
        print("   !! CSF not installed (pip install cloth-simulation-filter) -> using simple grid-minimum fallback")
        return grid_min_ground(xyz, cell=res * 2, tol=thr)
    csf = CSF.CSF()
    csf.params.bSloopSmooth = slope
    csf.params.cloth_resolution = res
    csf.params.rigidness = rigid
    csf.params.time_step = time_step
    csf.params.class_threshold = thr
    csf.params.interations = iters          # (sic) the attribute really is spelled like this in CSF
    csf.setPointCloud(np.ascontiguousarray(xyz, dtype=np.float64))
    g, ng = CSF.VecInt(), CSF.VecInt()
    csf.do_filtering(g, ng)
    mask = np.zeros(len(xyz), bool)
    mask[np.array(g, dtype=np.int64)] = True
    return mask


def grid_min_ground(xyz, cell=2.0, tol=0.3):
    ij = np.floor((xyz[:, :2] - xyz[:, :2].min(0)) / cell).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    zmin = pd.Series(xyz[:, 2]).groupby(key).transform("min").to_numpy()
    return xyz[:, 2] <= zmin + tol


def make_dtm(gxyz):
    lin = LinearNDInterpolator(gxyz[:, :2], gxyz[:, 2])
    nn = NearestNDInterpolator(gxyz[:, :2], gxyz[:, 2])

    def dtm(xy):
        z = lin(xy)
        bad = np.isnan(z)
        if bad.any():
            z[bad] = nn(xy[bad])
        return z
    return dtm


def count_stems(xyh, lo=1.2, hi=1.4, eps=0.25, min_pts=3):
    """Number of separate stems in the breast-height slab (clusters of points). >1 => several trees merged into one segment."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    sl = xyh[(xyh[:, 2] >= lo) & (xyh[:, 2] <= hi), :2]
    if len(sl) < min_pts:
        return 0
    pr = cKDTree(sl).query_pairs(eps, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sl), len(sl))), directed=False)
    return int((np.bincount(lab, minlength=n) >= min_pts).sum())


def strip_mask(xyz, width=2.0, ref=None):
    """Thin strip (for cross-section figures), centred on the Y position that holds the most `ref` points (e.g. trees)."""
    y = xyz[:, 1] if ref is None else xyz[ref, 1]
    bins = np.arange(y.min(), y.max() + width, width / 2)
    hist, _ = np.histogram(y, bins)
    yc = bins[hist.argmax()] + width / 4
    return np.abs(xyz[:, 1] - yc) < width / 2


# =============================================================================
# Graph / cut-pursuit / watershed
# =============================================================================
def knn_edges(xyz, k=10, max_dist=None):
    n = len(xyz)
    d, nb = cKDTree(xyz).query(xyz, k=k + 1, workers=-1)
    src = np.repeat(np.arange(n), k); dst = nb[:, 1:].ravel(); dd = d[:, 1:].ravel()
    u, v = np.minimum(src, dst), np.maximum(src, dst)
    m = u != v
    if max_dist:
        m &= dd <= max_dist
    u, v, dd = u[m], v[m], dd[m]
    _, idx = np.unique(u.astype(np.int64) * n + v, return_index=True)   # undirected edge listed once
    u, v, dd = u[idx], v[idx], dd[idx]
    o = np.argsort(u, kind="stable")
    return u[o], v[o], dd[o]


def cut_pursuit(F, edges, lam, min_comp, K=4, verbose=False):
    """
    d0-dist cut-pursuit (Landrieu & Obozinski) via `pycut_pursuit` (pip install pycut-pursuit, needs numpy<2).
    Minimises  sum_i ||F_i - x_i||^2  +  lam * sum_{(i,j) in E, x_i != x_j} w_ij
    -> piecewise-constant approximation of the features F; each constant piece = one segment.
    """
    from pycut_pursuit.cp_d0_dist import cp_d0_dist
    u, v, w = edges
    V, D = F.shape
    first_edge = np.zeros(V + 1, dtype=np.uint32)
    first_edge[1:] = np.cumsum(np.bincount(u, minlength=V))
    Y = np.asfortranarray(F.T.astype(np.float32))                      # (D, V), column-major as the C++ code expects
    comp, _ = cp_d0_dist(D, Y, first_edge, v.astype(np.uint32), edge_weights=(lam * w).astype(np.float32),
                         min_comp_weight=float(min_comp), cp_it_max=10, cp_dif_tol=1e-3, K=K,
                         verbose=verbose, max_num_threads=0)
    return np.asarray(comp, dtype=np.int64).ravel()


def cut_pursuit_by_cc(F, edges, lam, min_comp, K=4):
    """
    Run cut-pursuit separately inside every connected component of the kNN graph.
    (Tested with pycut-pursuit 0.1.4: on a graph that is NOT connected, e.g. two well separated trees,
     the library returns a single component, so the connected parts are split here first.)
    Connected parts with fewer than min_comp points are noise -> label -1.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    u, v, w = edges
    V = len(F)
    ncc, cc = connected_components(coo_matrix((np.ones(len(u)), (u, v)), shape=(V, V)), directed=False)
    size = np.bincount(cc, minlength=ncc)
    vo = np.argsort(cc, kind="stable"); vb = np.searchsorted(cc[vo], np.arange(ncc + 1))
    cu = cc[u]; eo = np.argsort(cu, kind="stable"); eb = np.searchsorted(cu[eo], np.arange(ncc + 1))
    local = np.empty(V, dtype=np.int64); local[vo] = np.arange(V) - vb[cc[vo]]
    lab = -np.ones(V, dtype=np.int64); nxt = 0
    for c in np.flatnonzero(size >= min_comp):
        verts = vo[vb[c]:vb[c + 1]]
        if size[c] < 2 * min_comp:
            lab[verts] = nxt; nxt += 1; continue
        ei = eo[eb[c]:eb[c + 1]]
        comp = cut_pursuit(F[verts], (local[u[ei]], local[v[ei]], w[ei]), lam, min_comp, K)
        lab[verts] = nxt + comp; nxt += int(comp.max()) + 1
    return lab


# =============================================================================
# Optional: stem-seeded merge of cut-pursuit superpoints  (--stem_merge)
# =============================================================================
def detect_stems(Q, hq, eps=0.25, lo=1.2, hi=1.4, min_pts=3, max_extent=1.0, cont_r=0.35,
                 bands=((0.6, 1.0), (1.6, 2.0)), min_band_pts=3):
    """
    Stems = compact point clusters in the breast-height slab that continue below and above it
    (points at 0.6-1.0 m and 1.6-2.0 m within cont_r of the cluster centre). Returns (xy centres, point-index lists).
    """
    idx = np.flatnonzero((hq >= lo) & (hq <= hi))
    if len(idx) < min_pts:
        return np.zeros((0, 2)), []
    xy = Q[idx, :2]
    pr = cKDTree(xy).query_pairs(eps, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(xy),) * 2), directed=False)
    all_xy = cKDTree(Q[:, :2])
    order = np.argsort(lab, kind="stable"); bnd = np.searchsorted(lab[order], np.arange(n + 1))
    cx, cp = [], []
    for c in range(n):
        mem = order[bnd[c]:bnd[c + 1]]
        if len(mem) < min_pts or np.ptp(xy[mem], axis=0).max() > max_extent:
            continue
        ctr = xy[mem].mean(0)
        hh = hq[all_xy.query_ball_point(ctr, cont_r)]
        if all(((hh >= b0) & (hh <= b1)).sum() >= min_band_pts for b0, b1 in bands):
            cx.append(ctr); cp.append(idx[mem])
    return np.array(cx).reshape(-1, 2), cp


def nearest_stem_labels(Q, stem_xy, max_radius):
    """Ablation baseline WITHOUT cut-pursuit: every point goes to the horizontally nearest stem."""
    d, i = cKDTree(stem_xy).query(Q[:, :2], distance_upper_bound=max_radius, workers=-1)
    return np.where(np.isfinite(d), i, -1)


def stem_merge(Q, seg, edges, stem_xy, stem_pts, max_radius=8.0, mode="vote"):
    """
    Cut-pursuit gives geometrically coherent superpoints (use a LOW lambda -> slight over-segmentation).
    The stems only decide which superpoints belong together:
      1. every stem is attached to the superpoint that holds it (a superpoint with several stems is split between them),
      2. superpoint graph: nodes = superpoints, edges = kNN edges between them, cost = centroid distance (weak links cost more),
      3. each superpoint joins the stem that is horizontally nearest for the majority of its points (mode="vote"), or the stem
         it is cheapest to reach over the superpoint graph (mode="geodesic"). Only superpoints linked to a stem in the graph count.
    Superpoints that no stem reaches (poles, fences, shrubs without a stem) or that are farther than max_radius stay unlabelled (-1).
    """
    u, v, _ = edges
    lab = seg.copy()
    S = len(stem_xy)
    stem_sp = np.full(S, -1)
    lab_tree = None
    for s in range(S):
        l = lab[stem_pts[s]]; l = l[l >= 0]
        if len(l):
            stem_sp[s] = np.bincount(l).argmax()
        else:                                                   # stem sits in a dropped tiny piece -> nearest labelled vertex
            if lab_tree is None:
                li = np.flatnonzero(lab >= 0); lab_tree = (cKDTree(Q[li]), li)
            d, j = lab_tree[0].query(Q[stem_pts[s]].mean(0))
            if d < 1.0:
                stem_sp[s] = lab[lab_tree[1][j]]
    keep = stem_sp >= 0
    nxt = int(lab.max()) + 1
    for sp in np.unique(stem_sp[keep]):                         # split superpoints that hold several stems
        ss = np.flatnonzero(stem_sp == sp)
        if len(ss) < 2:
            continue
        pts = np.flatnonzero(lab == sp)
        near = np.linalg.norm(Q[pts, None, :2] - stem_xy[ss][None], axis=2).argmin(1)
        for k, s in enumerate(ss[1:], start=1):
            lab[pts[near == k]] = nxt; stem_sp[s] = nxt; nxt += 1
    L = nxt
    ok = lab >= 0
    cn = np.bincount(lab[ok], minlength=L)
    cxy = np.column_stack([np.bincount(lab[ok], weights=Q[ok, k], minlength=L) for k in range(2)]) / np.maximum(cn, 1)[:, None]
    m = ok[u] & ok[v] & (lab[u] != lab[v])
    lo_, hi_ = np.minimum(lab[u][m], lab[v][m]), np.maximum(lab[u][m], lab[v][m])
    key, cnt = np.unique(lo_.astype(np.int64) * L + hi_, return_counts=True)
    ia, ib = key // L, key % L
    cost = np.linalg.norm(cxy[ia] - cxy[ib], axis=1) * (1 + 1 / np.sqrt(cnt)) + 1e-6
    G = coo_matrix((cost, (ia, ib)), shape=(L, L)).tocsr()
    seeds, stem_ids = stem_sp[keep], np.flatnonzero(keep)
    dist, _, src = dijkstra(G, directed=False, indices=seeds, min_only=True, return_predecessors=True)
    reach = np.isfinite(dist) & (src >= 0)                      # superpoint is linked to at least one stem
    node_tree = np.full(L, -1)
    if mode == "vote":
        # every superpoint joins the stem that is nearest for the MAJORITY of its points
        near = nearest_stem_labels(Q, stem_xy, max_radius)
        mk = ok & (near >= 0)
        votes = np.bincount(lab[mk].astype(np.int64) * S + near[mk], minlength=L * S).reshape(L, S)
        win = votes.argmax(1)
        node_tree = np.where(reach & (votes.max(1) > 0), win, -1)
    else:                                                       # "geodesic": cheapest path over the superpoint graph
        seed_to_stem = dict(zip(seeds.tolist(), stem_ids.tolist()))
        for nd in np.flatnonzero((cn > 0) & reach):
            st_ = seed_to_stem[int(src[nd])]
            if np.linalg.norm(cxy[nd] - stem_xy[st_]) <= max_radius:
                node_tree[nd] = st_
    return np.where(ok, node_tree[np.maximum(lab, 0)], -1)


def label_quality(lab, edges, min_piece=50):
    """Label-free quality measures: assigned share, share of kNN edges that cross a label boundary, connected pieces per tree."""
    u, v, _ = edges
    m = (lab[u] >= 0) & (lab[v] >= 0)
    cut = float((lab[u][m] != lab[v][m]).mean()) if m.any() else np.nan
    same = m & (lab[u] == lab[v])
    n = len(lab)
    ncc, cc = connected_components(coo_matrix((np.ones(same.sum()), (u[same], v[same])), shape=(n, n)), directed=False)
    size = np.bincount(cc, minlength=ncc)
    piece_lab = np.full(ncc, -1); piece_lab[cc] = lab
    big = (size >= min_piece) & (piece_lab >= 0)
    per_tree = np.bincount(piece_lab[big]) if big.any() else np.array([0])
    per_tree = per_tree[per_tree > 0]
    return dict(n_trees=int(len(per_tree)), assigned_pct=100 * float((lab >= 0).mean()),
                edge_cut_pct=100 * cut, pieces_per_tree=float(per_tree.mean()) if len(per_tree) else np.nan)


def chm_grid(xy, hag, cell):
    mn = xy.min(0)
    ij = np.floor((xy - mn) / cell).astype(np.int64)
    shape = tuple(ij.max(0) + 1)                                        # (nx, ny)
    chm = np.zeros(shape[::-1], dtype=np.float32)                       # indexed [iy, ix]
    flat = ij[:, 1] * shape[0] + ij[:, 0]
    o = np.argsort(hag)
    chm.ravel()[flat[o]] = hag[o]                                       # last write = max
    return chm, mn, ij


def watershed_trees(xy, hag, cell=0.5, sigma=1.0, h=1.0, min_h=3.0):
    """
    CHM + h-maxima markers + watershed. Independent baseline and cross-check for cut-pursuit.
    h-maxima = only tops that rise at least `h` metres above the saddle to their neighbours count as trees,
    which separates a lower tree standing next to a taller one (a plain local-maximum window does not).
    """
    chm, mn, ij = chm_grid(xy, hag, cell)
    sm = gaussian_filter(chm, sigma)
    mk, n = ndi.label(h_maxima(sm, h) & (sm >= min_h))
    pk = np.array(ndi.center_of_mass(mk > 0, mk, range(1, n + 1))).reshape(-1, 2)
    lab = watershed(-sm, mk, mask=sm > 0.5 * min_h)
    return lab[ij[:, 1], ij[:, 0]] - 1, chm, mn, pk                   # -1 = unlabelled


def label_colors(lab):
    rng = np.random.default_rng(3)
    pal = rng.random((max(lab.max(), 0) + 2, 3)) * 0.8 + 0.1
    c = pal[lab]
    c[lab < 0] = 0.85
    return c


def relabel(lab, min_n):
    """Drop segments with fewer than min_n points (-> -1) and renumber 0..N-1."""
    lab = lab.copy()
    cnt = np.bincount(lab[lab >= 0])
    lab[(lab >= 0) & (cnt[np.maximum(lab, 0)] < min_n)] = -1
    ok = np.unique(lab[lab >= 0])
    remap = -np.ones(lab.max() + 2, dtype=np.int64); remap[ok] = np.arange(len(ok))
    return np.where(lab >= 0, remap[np.maximum(lab, 0)], -1)


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", default="KNTU_Data.las")
    ap.add_argument("--outdir", default="out_02_forest")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"), help="optional crop (original coordinates)")
    ap.add_argument("--voxel", type=float, default=0.10, help="pre-downsampling voxel (m); 0 = off. 0.10-0.15 keeps structure and makes graph steps fast")
    # CSF
    ap.add_argument("--csf_res", type=float, default=1.0, help="cloth resolution (m)")
    ap.add_argument("--csf_rigid", type=int, default=2, help="1 = steep terrain, 2 = relief, 3 = flat")
    ap.add_argument("--csf_thr", type=float, default=0.5, help="class threshold (m)")
    ap.add_argument("--min_hag", type=float, default=0.3, help="drop everything below this height above ground")
    ap.add_argument("--max_hag", type=float, default=60.0)
    # outliers
    ap.add_argument("--sor_k", type=int, default=12)
    ap.add_argument("--sor_std", type=float, default=3.5)
    # cut-pursuit
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--feat_scale", type=float, default=5.0, help="crown scale (m): features are (x,y)/feat_scale")
    ap.add_argument("--wz", type=float, default=0.0, help="weight of the height feature (0 = purely horizontal, recommended)")
    ap.add_argument("--lambdas", default="0.1,0.3,1,3,10,30,100", help="lambda sweep")
    ap.add_argument("--lam", type=float, default=None, help="regularisation strength; default = chosen automatically from the sweep")
    ap.add_argument("--min_comp", type=int, default=300, help="min points per segment (cut-pursuit merges smaller ones)")
    ap.add_argument("--min_tree_h", type=float, default=3.0)
    ap.add_argument("--max_elong", type=float, default=1.6, help="quality screen: max elongation (major/minor axis) of a single crown; merged trees are elongated")
    ap.add_argument("--stem_merge", action="store_true", help="OPTIONAL hybrid: merge the cut-pursuit superpoints around the stems detected at 1.3 m (use a low --lam, e.g. 1-3)")
    ap.add_argument("--stem_max_radius", type=float, default=8.0, help="stem merge: max horizontal distance (m) between a stem and the superpoints it may own")
    ap.add_argument("--stem_min_pts", type=int, default=3, help="stem merge: min points of a stem cluster in the breast-height slab")
    ap.add_argument("--max_stems", type=int, default=1, help="quality screen: max number of stems at 1.3 m (2+ stems = several trees merged)")
    ap.add_argument("--border_margin", type=float, default=0.5, help="segments closer than this to the scene border are flagged as cut off")
    ap.add_argument("--gallery_n", type=int, default=16, help="how many segments to show in the candidate gallery")
    ap.add_argument("--ws_h", type=float, default=0.5, help="h-maxima depth (m) for the watershed baseline: a top must stand this far above its saddle")
    # selection / metrics
    ap.add_argument("--trees", default=None, help="manual choice of 3 segment ids, e.g. 12,40,57")
    ap.add_argument("--n_trees", type=int, default=3)
    ap.add_argument("--tree_voxel", type=float, default=0.05)
    ap.add_argument("--cell", type=float, default=0.5, help="CHM / height-map cell size (m)")
    ap.add_argument("--no_sweeps", action="store_true", help="skip the parameter-comparison runs (faster)")
    a = ap.parse_args()
    out = a.outdir
    os.makedirs(out, exist_ok=True)
    counts = {}

    # ------------------------------------------------------------------ 1. load
    print("1) loading")
    raw_abs = fu.read_las_xyz(a.input)
    if a.bbox:
        x0, y0, x1, y1 = a.bbox
        raw_abs = raw_abs[(raw_abs[:, 0] >= x0) & (raw_abs[:, 0] <= x1) & (raw_abs[:, 1] >= y0) & (raw_abs[:, 1] <= y1)]
    origin = raw_abs.min(0)
    raw = raw_abs - origin
    counts["raw"] = len(raw)
    P = fu.voxelize(raw, a.voxel)["centroids"] if a.voxel > 0 else raw
    counts["pre-downsampled"] = len(P)
    print(f"   {len(raw):,} points -> {len(P):,} after {a.voxel} m voxel centroids; extent {np.ptp(raw, 0).round(1)} m")

    # ------------------------------------------------------------------ 2. CSF
    print("2) CSF ground filtering")
    t = time.time()
    is_g = run_csf(P, a.csf_res, a.csf_rigid, a.csf_thr)
    print(f"   ground {is_g.sum():,} ({100 * is_g.mean():.1f} %) / non-ground {(~is_g).sum():,}   [{time.time() - t:.0f} s]")
    counts["ground"], counts["non-ground"] = int(is_g.sum()), int((~is_g).sum())
    sm = strip_mask(P, 3.0, ref=~is_g)

    if not a.no_sweeps:
        cfgs = [(0.5, a.csf_rigid, a.csf_thr), (a.csf_res, a.csf_rigid, a.csf_thr), (2.0 * max(a.csf_res, 1.0), a.csf_rigid, a.csf_thr), (a.csf_res, 1, a.csf_thr), (a.csf_res, 3, a.csf_thr)]
        cfgs = list(dict.fromkeys(cfgs))
        fig, axs = plt.subplots(len(cfgs), 1, figsize=(14, 2.6 * len(cfgs)), sharex=True)
        for ax, (r, rg, th) in zip(np.atleast_1d(axs), cfgs):
            g = run_csf(P, r, rg, th)
            ax.scatter(P[sm & ~g, 0], P[sm & ~g, 2], s=0.3, c=fu.C_CROWN, label="non-ground")
            ax.scatter(P[sm & g, 0], P[sm & g, 2], s=0.8, c=fu.C_TRUNK, label="ground")
            ax.set_title(f"cloth resolution {r:g} m, rigidness {rg}, threshold {th:g} m  ->  ground {100 * g.mean():.1f} %", loc="left")
            ax.set_ylabel("Z (m)")
        np.atleast_1d(axs)[0].legend(markerscale=8, loc="upper right"); np.atleast_1d(axs)[-1].set_xlabel("X (m)  -  3 m wide cross-section")
        fu.savefig(fig, out, "10_csf_parameter_comparison.png")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    axs[0].scatter(P[~is_g, 0], P[~is_g, 1], s=0.2, c=fu.C_CROWN); axs[0].scatter(P[is_g, 0], P[is_g, 1], s=0.2, c=fu.C_TRUNK, alpha=0.3)
    axs[0].set_aspect("equal"); axs[0].set_title("CSF result, top view (brown = ground)"); axs[0].set_xlabel("X (m)"); axs[0].set_ylabel("Y (m)")
    axs[1].scatter(P[sm & ~is_g, 0], P[sm & ~is_g, 2], s=0.3, c=fu.C_CROWN, label="non-ground")
    axs[1].scatter(P[sm & is_g, 0], P[sm & is_g, 2], s=0.8, c=fu.C_TRUNK, label="ground")
    axs[1].set_title("Cross-section (3 m strip)"); axs[1].legend(markerscale=8); axs[1].set_xlabel("X (m)"); axs[1].set_ylabel("Z (m)")
    fu.savefig(fig, out, "11_csf_result.png")

    # ------------------------------------------------------------------ 3. height above ground
    print("3) DTM + height above ground")
    dtm = make_dtm(P[is_g])
    hag = P[:, 2] - dtm(P[:, :2])
    keep = (~is_g) & (hag >= a.min_hag) & (hag <= a.max_hag)
    Q, hq = P[keep], hag[keep]
    counts["above min_hag"] = len(Q)
    g_xy = P[is_g][:, :2]
    gx, gy = np.linspace(P[:, 0].min(), P[:, 0].max(), 300), np.linspace(P[:, 1].min(), P[:, 1].max(), 300)
    dtm_img = dtm(np.c_[np.repeat(gx[None], 300, 0).ravel(), np.repeat(gy[:, None], 300, 1).ravel()]).reshape(300, 300)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(dtm_img, origin="lower", extent=[gx[0], gx[-1], gy[0], gy[-1]], cmap="terrain")
    plt.colorbar(im, label="ground elevation (m, local)"); ax.set_title("Digital terrain model from CSF ground points"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    fu.savefig(fig, out, "12_dtm.png")

    # ------------------------------------------------------------------ 4. outliers
    print("4) outlier removal")
    k_ok, md, thr = fu.sor(Q, a.sor_k, a.sor_std)
    print(f"   removed {(~k_ok).sum():,} points ({100 * (~k_ok).mean():.2f} %), threshold {thr:.3f} m")
    if not a.no_sweeps:
        ratios = [2.0, 3.0, a.sor_std, 5.0, 7.0]
        ratios = sorted(set(ratios))
        qs = strip_mask(Q, 3.0)
        fig, axs = plt.subplots(len(ratios), 1, figsize=(14, 2.6 * len(ratios)), sharex=True)
        frac = []
        for ax, r in zip(np.atleast_1d(axs), ratios):
            kk, _, th = fu.sor(Q, a.sor_k, r); frac.append(100 * (~kk).mean())
            ax.scatter(Q[qs & kk, 0], Q[qs & kk, 2], s=0.3, c="gray")
            ax.scatter(Q[qs & ~kk, 0], Q[qs & ~kk, 2], s=4, c="red", label="removed")
            ax.set_title(f"std_ratio = {r:g}  ->  removes {frac[-1]:.2f} % of points (threshold {th:.3f} m)", loc="left"); ax.set_ylabel("Z (m)")
        np.atleast_1d(axs)[0].legend(markerscale=2, loc="upper right"); np.atleast_1d(axs)[-1].set_xlabel("X (m)  -  3 m wide cross-section")
        fu.savefig(fig, out, "13_outlier_parameter_comparison.png")
        fig, ax = plt.subplots(figsize=(5.5, 4)); ax.plot(ratios, frac, "o-"); ax.set_xlabel("std_ratio"); ax.set_ylabel("% points removed"); ax.set_title("Outlier removal sensitivity"); ax.grid(alpha=0.3)
        fu.savefig(fig, out, "14_outlier_sensitivity.png")
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True, sharey=True)
    axs[0].scatter(Q[:, 0], Q[:, 1], s=0.2, c=hq, cmap="viridis"); axs[0].set_title(f"Before outlier removal ({len(Q):,} pts)")
    axs[1].scatter(Q[k_ok, 0], Q[k_ok, 1], s=0.2, c=hq[k_ok], cmap="viridis"); axs[1].scatter(Q[~k_ok, 0], Q[~k_ok, 1], s=6, c="red", label="removed")
    axs[1].set_title(f"After ({k_ok.sum():,} pts)"); axs[1].legend(markerscale=2)
    for ax in axs: ax.set_aspect("equal"); ax.set_xlabel("X (m)")
    fu.savefig(fig, out, "15_outlier_removal_result.png")
    Q, hq = Q[k_ok], hq[k_ok]
    counts["after outlier removal"] = len(Q)

    # ------------------------------------------------------------------ 5. segmentation
    print("5) tree segmentation")
    ws_lab, chm, chm_o, peaks = watershed_trees(Q[:, :2], hq, a.cell, h=a.ws_h, min_h=a.min_tree_h)
    print(f"   CHM-watershed baseline: {len(peaks)} tree tops")
    edges = knn_edges(Q, a.knn, max_dist=max(0.5, 4 * a.voxel) if a.voxel > 0 else None)
    w = np.exp(-(edges[2] / np.median(edges[2])) ** 2); w /= w.mean()
    edges = (edges[0], edges[1], w)
    feats = [Q[:, 0] / a.feat_scale, Q[:, 1] / a.feat_scale] + ([a.wz * hq / a.feat_scale] if a.wz > 0 else [])
    F = np.column_stack(feats)
    print(f"   graph: {len(Q):,} vertices, {len(edges[0]):,} edges, {F.shape[1]} features")

    seg_name = "cut-pursuit"
    sweep = []
    try:
        for lam in [float(x) for x in a.lambdas.split(",")]:
            t = time.time()
            lab = relabel(cut_pursuit_by_cc(F, edges, lam, a.min_comp), a.min_comp)
            sweep.append((lam, lab))
            print(f"   lambda = {lam:<7g} -> {lab.max() + 1:>4d} segments   [{time.time() - t:.0f} s]")
        Ns = np.array([l.max() + 1 for _, l in sweep], float)
        if a.lam is None:
            # starting point only: the lambda whose segment count is closest to the number of CHM tree tops
            # (independent evidence). Always check the lambda-comparison figure and override with --lam.
            ib = int(np.argmin(np.abs(np.log(np.maximum(Ns, 1)) - np.log(max(len(peaks), 1)))))
            lam_use = sweep[ib][0]
            print(f"   automatic starting point: lambda = {lam_use:g}  ({int(Ns[ib])} segments vs {len(peaks)} CHM tree tops)")
        else:
            lam_use = a.lam
        seg = relabel(cut_pursuit_by_cc(F, edges, lam_use, a.min_comp), a.min_comp)

        sel = sweep if len(sweep) <= 6 else [sweep[i] for i in np.linspace(0, len(sweep) - 1, 6).astype(int)]
        nc = 3; nr = int(np.ceil(len(sel) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(5.5 * nc, 5 * nr), squeeze=False)
        for ax, (lam, lab) in zip(axs.ravel(), sel):
            o = np.argsort(hq)
            ax.scatter(Q[o, 0], Q[o, 1], s=0.2, c=label_colors(lab)[o]); ax.set_aspect("equal")
            ax.set_title(f"lambda = {lam:g}  ->  {lab.max() + 1} segments")
        for ax in axs.ravel()[len(sel):]: ax.axis("off")
        fu.savefig(fig, out, "20_cutpursuit_lambda_comparison.png")
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.semilogx([l for l, _ in sweep], Ns, "o-"); ax.axvline(lam_use, c="r", ls="--", label=f"chosen lambda = {lam_use:g}")
        ax.axhline(len(peaks), c="gray", ls=":", label=f"CHM-watershed tops = {len(peaks)}")
        ax.set_xlabel("regularisation strength lambda"); ax.set_ylabel("number of segments"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("Cut-pursuit: segments vs. lambda")
        fu.savefig(fig, out, "21_cutpursuit_N_vs_lambda.png")
    except ImportError as e:
        print(f"   !! cut-pursuit not available ({e}).\n   !! pip install pycut-pursuit  (it needs numpy<2)  -> falling back to the CHM-watershed result")
        seg, lam_use, seg_name = relabel(ws_lab, a.min_comp), float("nan"), "CHM-watershed (fallback)"

    n_seg = seg.max() + 1
    print(f"   {seg_name}: {n_seg} segments kept (>= {a.min_comp} points)")
    counts["segmented points"] = int((seg >= 0).sum())

    o = np.argsort(hq)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), sharex=True, sharey=True)
    for ax, lab, t in [(axs[0], seg, f"{seg_name}, lambda = {lam_use:g}: {n_seg} segments"),
                       (axs[1], relabel(ws_lab, a.min_comp), f"CHM-watershed baseline: {relabel(ws_lab, a.min_comp).max() + 1} segments")]:
        ax.scatter(Q[o, 0], Q[o, 1], s=0.2, c=label_colors(lab)[o]); ax.set_aspect("equal"); ax.set_title(t); ax.set_xlabel("X (m)")
    axs[0].set_ylabel("Y (m)")
    fu.savefig(fig, out, "22_segmentation_vs_watershed.png")

    # ------------------------------------------------------------------ 5b. optional hybrid: stems decide which superpoints belong together
    if a.stem_merge:
        print("5b) stem-seeded merge of the cut-pursuit superpoints (optional hybrid)")
        stem_xy, stem_pts = detect_stems(Q, hq, eps=max(2.5 * a.voxel, 0.25), min_pts=a.stem_min_pts)
        print(f"   {len(stem_xy)} stems detected at 1.3 m")
        if len(stem_xy) == 0:
            print("   !! no stems found (airborne data? sparse trunks?) -> hybrid skipped")
            a.stem_merge = False
        else:
            cp_lab = seg
            merged = stem_merge(Q, cp_lab, edges, stem_xy, stem_pts, a.stem_max_radius)
            stem_only = nearest_stem_labels(Q, stem_xy, a.stem_max_radius)
            variants = [(f"A) cut-pursuit only (lambda = {lam_use:g})", cp_lab), ("B) stems only (nearest stem, no cut-pursuit)", stem_only),
                        ("C) hybrid: cut-pursuit superpoints + stem merge", merged)]
            qual = pd.DataFrame([dict(variant=t[:2], **label_quality(l, edges)) for t, l in variants])
            qual.to_csv(os.path.join(out, "stem_merge_comparison.csv"), index=False)
            print(qual.round(2).to_string(index=False))
            fig, axs = plt.subplots(1, 3, figsize=(20, 6.8), sharex=True, sharey=True)
            for ax, (t, l), (_, r) in zip(axs, variants, qual.iterrows()):
                o = np.argsort(hq)
                ax.scatter(Q[o, 0], Q[o, 1], s=0.2, c=label_colors(l)[o]); ax.scatter(stem_xy[:, 0], stem_xy[:, 1], marker="x", s=25, c="k", lw=1, label="stems @ 1.3 m")
                ax.set_aspect("equal"); ax.set_xlabel("X (m)")
                ax.set_title(f"{t}\n{int(r.n_trees)} trees | assigned {r.assigned_pct:.0f} % | boundary edges {r.edge_cut_pct:.2f} % | pieces/tree {r.pieces_per_tree:.2f}", fontsize=9)
            axs[0].set_ylabel("Y (m)"); axs[0].legend(loc="upper left")
            fu.savefig(fig, out, "23_stem_merge_comparison.png")
            seg = relabel(merged, a.min_comp); n_seg = seg.max() + 1
            seg_name += " + stem merge"
            counts["segmented points"] = int((seg >= 0).sum())
            print(f"   hybrid result: {n_seg} trees (one per stem)")

    # ------------------------------------------------------------------ 6. rank + choose 3 trees
    print("6) choosing well-extracted trees")
    order = np.argsort(seg, kind="stable"); sl = seg[order]
    bounds = np.searchsorted(sl, np.arange(-1, n_seg + 1))
    rows = []
    xy_min, xy_max = Q[:, :2].min(0), Q[:, :2].max(0)
    for s in range(n_seg):
        idx = order[bounds[s + 1]:bounds[s + 2]]
        xy, hh = Q[idx, :2], hq[idx]
        hull_a = ConvexHull(xy).volume if len(idx) > 3 else np.nan
        cells = len(np.unique(np.floor((xy - xy.min(0)) / 0.5).astype(np.int64), axis=0)) * 0.25
        wl = ws_lab[idx]; wl = wl[wl >= 0]
        if len(wl):
            mode = np.bincount(wl).argmax(); purity = (wl == mode).mean(); cover = (wl == mode).sum() / max((ws_lab == mode).sum(), 1)
        else:
            purity = cover = 0.0
        ev = np.sort(np.linalg.eigvalsh(np.cov((xy - xy.mean(0)).T)))[::-1]
        elong = float(np.sqrt(ev[0] / max(ev[1], 1e-9)))                 # ~1 for a round crown, >1.6 = probably merged
        border = bool((xy.min(0) - xy_min < a.border_margin).any() or (xy_max - xy.max(0) < a.border_margin).any())
        stems = count_stems(np.c_[xy, hh], eps=max(2.5 * a.voxel, 0.25))
        rows.append(dict(seg_id=s, n_points=len(idx), H_max=float(hh.max()), H_p99=float(np.percentile(hh, 99)), cx=xy[:, 0].mean(), cy=xy[:, 1].mean(),
                         hull_area=hull_a, solidity=min(cells / hull_a, 1.0) if hull_a > 0 else 0, ws_purity=purity, ws_coverage=cover, elongation=elong, n_stems=stems, touches_border=border))
    st = pd.DataFrame(rows)
    ws_ok = True if a.stem_merge else ((st.ws_purity >= 0.8) & (st.ws_coverage >= 0.6))   # the CHM watershed cannot judge stem-seeded trees
    st["eligible"] = (st.H_max >= a.min_tree_h) & (~st.touches_border) & ws_ok & (st.solidity >= 0.5) & (st.elongation <= a.max_elong) & (st.n_stems <= a.max_stems)
    st["score"] = st.solidity * (1.0 if a.stem_merge else st.ws_purity * st.ws_coverage) * np.log10(st.n_points)
    st.loc[st.touches_border | (st.H_max < a.min_tree_h), "score"] = 0.0
    st.sort_values("score", ascending=False).to_csv(os.path.join(out, "segment_statistics.csv"), index=False)
    cand = st[st.eligible].sort_values("score", ascending=False)
    print(f"   {len(st)} segments, {len(cand)} pass the quality screen (single stem, round, compact, agrees with the CHM watershed, not cut off by the border)")
    if a.trees:
        chosen = [int(x) for x in a.trees.split(",")]
    elif len(cand) >= a.n_trees:
        chosen = list(cand.seg_id.head(a.n_trees))
    else:
        chosen = list(st.sort_values("score", ascending=False).seg_id.head(a.n_trees))
        print("   !! fewer than %d segments pass the screen -> took the best-scoring ones instead.\n"
              "   !! Look at 30_candidate_gallery.png: pieces of trees -> raise --lam; several trees merged into one -> lower --lam." % a.n_trees)
    print(f"   chosen segment ids: {chosen}   (override with --trees id1,id2,id3 after checking 30_candidate_gallery.png)")

    rank = st.sort_values(["eligible", "score", "n_points"], ascending=False)
    show = list(rank.seg_id.head(a.gallery_n)) + [c for c in chosen if c not in list(rank.seg_id.head(a.gallery_n))]
    nc = 4; nr = int(np.ceil(max(len(show), 1) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 4.4 * nr), squeeze=False)
    for ax, s_ in zip(axs.ravel(), show):
        idx = order[bounds[s_ + 1]:bounds[s_ + 2]]
        ax.scatter(Q[idx, 0], hq[idx], s=0.3, c=hq[idx], cmap="viridis")
        ax.axhline(1.3, c="darkorange", ls=":", lw=0.8)
        r = st.loc[s_]; ax.set_aspect("equal")
        ax.set_title(f"id {s_}{'  *CHOSEN*' if s_ in chosen else ''}{'  (passes screen)' if r.eligible else ''}\nn={int(r.n_points):,}  H={r.H_max:.1f} m  stems@1.3m={int(r.n_stems)}  elong={r.elongation:.2f}"
                     f"{'  EDGE' if r.touches_border else ''}", fontsize=8, color="red" if s_ in chosen else ("green" if r.eligible else "k"))
    for ax in axs.ravel()[len(show):]: ax.axis("off")
    fig.suptitle(f"Candidate trees at lambda = {lam_use:g} (side views, colour = height above ground, dotted line = 1.3 m)", y=0.995)
    fu.savefig(fig, out, "30_candidate_gallery.png")

    # ------------------------------------------------------------------ 6b. parameters of the chosen trees (full-resolution points)
    print("7) parameters of the chosen trees")
    raw_hag = raw[:, 2] - dtm(raw[:, :2])
    tol = max(1.5 * a.voxel, 0.1)
    metrics, details = [], {}
    for s in chosen:
        idx = order[bounds[s + 1]:bounds[s + 2]]
        sp = Q[idx]
        lo, hi = sp[:, :2].min(0) - tol, sp[:, :2].max(0) + tol
        m = (raw[:, 0] >= lo[0]) & (raw[:, 0] <= hi[0]) & (raw[:, 1] >= lo[1]) & (raw[:, 1] <= hi[1]) & (raw_hag >= a.min_hag)
        cand_pts = np.flatnonzero(m)
        d, _ = cKDTree(sp).query(raw[cand_pts], k=1, workers=-1)
        sel_i = cand_pts[d <= tol]
        tp = np.c_[raw[sel_i, :2], raw_hag[sel_i]]                       # z := height above ground
        met, det = fu.compute_tree_metrics(tp, z0=0.0, voxel=a.tree_voxel, method="width_jump", breast_h=1.3, clear=a.min_hag)
        met = dict(seg_id=s, **met); metrics.append(met); details[s] = (met, det, tp)
        print(f"   tree {s}: n={len(tp):,}  TH={met['TH_m']:.2f} m  CBH={met['CBH_m']:.2f} m  CW={met['CW_mean_m']:.2f} m  DBH={met['DBH_cm']:.1f} cm  V_hull={met['V_crown_hull_m3']:.1f} m3")
        fu.plot_tree_overview(det, met, f"Tree (segment {s}) - {seg_name}", out, f"31_tree_{s}_overview.png")
        fu.write_las(os.path.join(out, f"tree_{s}.las"), np.c_[tp[:, :2] + origin[:2], tp[:, 2] + dtm(tp[:, :2]) + origin[2]])
    md_ = pd.DataFrame(metrics)
    md_.to_csv(os.path.join(out, "chosen_trees_parameters.csv"), index=False)

    # ------------------------------------------------------------------ 7. average height + comparison figures
    TH = md_.TH_m.to_numpy(); mean_h, std_h = TH.mean(), TH.std(ddof=1) if len(TH) > 1 else 0.0
    print(f"   AVERAGE HEIGHT of the {len(TH)} trees = {mean_h:.2f} m  (std {std_h:.2f} m)")
    fig, axs = plt.subplots(1, 5, figsize=(21, 4.5))
    labels = [f"tree {s}" for s in md_.seg_id]
    axs[0].bar(labels, TH, color=plt.cm.viridis(TH / TH.max())); axs[0].axhline(mean_h, c="r", ls="--", label=f"mean = {mean_h:.2f} m")
    axs[0].set_ylabel("tree height (m)"); axs[0].legend(); axs[0].set_title("Tree heights and their average")
    for ax, col, t in zip(axs[1:], ["CW_mean_m", "DBH_cm", "CBH_m"], ["Crown width (m)", "DBH (cm)", "Crown base height (m)"]):
        ax.bar(labels, md_[col]); ax.set_title(t)
    w_ = 0.35; x_ = np.arange(len(md_))
    axs[4].bar(x_ - w_ / 2, md_.V_crown_hull_m3, w_, label="crown (convex hull)"); axs[4].bar(x_ + w_ / 2, md_.V_canopy_voxel_m3, w_, label="canopy (voxels)")
    axs[4].set_xticks(x_); axs[4].set_xticklabels(labels); axs[4].set_title("Volumes (m³)"); axs[4].legend()
    fu.savefig(fig, out, "32_chosen_trees_comparison.png")
    pd.DataFrame([dict(n_trees=len(TH), mean_height_m=mean_h, std_height_m=std_h, min_m=TH.min(), max_m=TH.max())]).to_csv(os.path.join(out, "average_height.csv"), index=False)

    fig, axs = plt.subplots(1, len(chosen), figsize=(5.5 * len(chosen), 7), sharey=True)
    for ax, s in zip(np.atleast_1d(axs), chosen):
        met, det, tp = details[s]; cm = det["crown_mask_pts"]
        ax.scatter(tp[~cm, 0] - tp[:, 0].mean(), tp[~cm, 2], s=0.5, c=fu.C_TRUNK); ax.scatter(tp[cm, 0] - tp[:, 0].mean(), tp[cm, 2], s=0.3, c=fu.C_CROWN)
        ax.axhline(mean_h, c="r", ls="--", lw=1); ax.set_aspect("equal"); ax.set_title(f"tree {s}: TH = {met['TH_m']:.1f} m"); ax.set_xlabel("X (m)")
    np.atleast_1d(axs)[0].set_ylabel("height above ground (m)"); np.atleast_1d(axs)[-1].text(0.98, mean_h, f" mean {mean_h:.1f} m", color="r", transform=np.atleast_1d(axs)[-1].get_yaxis_transform(), ha="right", va="bottom")
    fu.savefig(fig, out, "33_chosen_trees_side_by_side.png")

    # ------------------------------------------------------------------ 8. height maps
    print("8) height maps")
    chm_ex = [chm_o[0], chm_o[0] + chm.shape[1] * a.cell, chm_o[1], chm_o[1] + chm.shape[0] * a.cell]
    chosen_c = {s: st.loc[s, ["cx", "cy"]].to_numpy(float) for s in chosen}

    def mark(ax):
        for s, (cx, cy) in chosen_c.items():
            ax.add_patch(plt.Circle((cx, cy), 0.5 * md_.set_index("seg_id").loc[s, "CW_mean_m"], fill=False, ec="red", lw=1.5))
            ax.text(cx, cy, f" {s}: {md_.set_index('seg_id').loc[s, 'TH_m']:.1f} m ", color="red", fontsize=8, weight="bold", bbox=dict(fc="white", ec="red", alpha=0.85, pad=1.5), ha="center", va="center")

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(np.ma.masked_less(chm, 0.01), origin="lower", extent=chm_ex, cmap="YlGn", interpolation="nearest", vmin=0)
    plt.colorbar(im, label="canopy height above ground (m)", fraction=0.046)
    ax.scatter(chm_o[0] + (peaks[:, 1] + 0.5) * a.cell, chm_o[1] + (peaks[:, 0] + 0.5) * a.cell, marker="^", s=18, c="k", label=f"tree tops (watershed) = {len(peaks)}")
    mark(ax); ax.legend(loc="upper right"); ax.set_title("Canopy height model (CHM) with the chosen trees"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    fu.savefig(fig, out, "40_height_map_CHM.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    o = np.argsort(hq)
    sc = ax.scatter(Q[o, 0], Q[o, 1], c=hq[o], s=0.6, cmap="turbo"); plt.colorbar(sc, label="height above ground (m)", fraction=0.046)
    mark(ax); ax.set_aspect("equal"); ax.set_title("Height map of the point cloud (top view)"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    fu.savefig(fig, out, "41_height_map_points.png")

    seg_h = st.set_index("seg_id").H_max.to_numpy()
    hv = np.where(seg >= 0, seg_h[np.maximum(seg, 0)], np.nan)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(Q[seg < 0, 0], Q[seg < 0, 1], s=0.2, c="0.85")
    m_ = seg >= 0; o = np.argsort(hv[m_])
    sc = ax.scatter(Q[m_][o, 0], Q[m_][o, 1], c=hv[m_][o], s=0.6, cmap="turbo"); plt.colorbar(sc, label="tree height = highest point of segment (m)", fraction=0.046)
    mark(ax); ax.set_aspect("equal"); ax.set_title(f"Tree height map ({seg_name}); mean height of chosen trees = {mean_h:.1f} m"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    fu.savefig(fig, out, "42_height_map_trees.png")

    with open(os.path.join(out, "chm.asc"), "w") as f:                  # open in CloudCompare / QGIS / ArcGIS
        f.write(f"ncols {chm.shape[1]}\nnrows {chm.shape[0]}\nxllcorner {chm_o[0] + origin[0]:.3f}\nyllcorner {chm_o[1] + origin[1]:.3f}\ncellsize {a.cell}\nNODATA_value -9999\n")
        np.savetxt(f, np.where(chm > 0, chm, -9999)[::-1], fmt="%.2f")

    # pipeline summary + LAS outputs
    fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(list(counts)[::-1], list(counts.values())[::-1], color="steelblue")
    for i, v in enumerate(list(counts.values())[::-1]): ax.text(v, i, f" {v:,}", va="center")
    ax.set_xlabel("number of points"); ax.set_title("Points remaining after each processing step"); ax.set_xlim(0, max(counts.values()) * 1.2)
    fu.savefig(fig, out, "50_pipeline_point_counts.png")

    Q_abs = Q + origin
    Q_abs[:, 2] = Q[:, 2] + origin[2]
    fu.write_las(os.path.join(out, "forest_nonground_segmented.las"), Q_abs, {"tree_id": seg.astype(np.int32), "hag": hq.astype(np.float32)})
    fu.write_las(os.path.join(out, "forest_ground.las"), P[is_g] + origin)
    with open(os.path.join(out, "parameters_used.json"), "w") as f:
        json.dump({**vars(a), "lambda_used": lam_use, "segmentation": seg_name, "chosen_segments": chosen, "point_counts": counts, "mean_height_m": mean_h}, f, indent=2, default=str)
    print(f"\nDone. Everything is in ./{out}/")


if __name__ == "__main__":
    main()
