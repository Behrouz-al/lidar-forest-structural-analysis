#!/usr/bin/env python3
"""
01_single_tree.py - Part 1A: one extracted tree (single_tree.las)

Pipeline
  1. read + robust outlier removal (statistical)
  2. voxel downsampling + voxel centres in real-world coordinates
  3. trunk / crown separation (Otsu on heights  vs.  width-profile jump detection)
  4. parameters: TH, crown width, DBH, CBH, crown (hull) volume, canopy (voxel) volume, base (voxel) volume
  5. voxel-size sensitivity
  Every step writes report-ready figures + CSV/JSON tables to --outdir.

Usage
  python 01_single_tree.py --input single_tree.las --voxel 0.05
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import forest_utils as fu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="single_tree.las")
    ap.add_argument("--outdir", default="out_01_single_tree")
    ap.add_argument("--voxel", type=float, default=0.05, help="voxel edge (m)")
    ap.add_argument("--method", choices=["width_jump", "otsu_z"], default="width_jump")
    ap.add_argument("--breast_h", type=float, default=1.3)
    ap.add_argument("--sor_k", type=int, default=16)
    ap.add_argument("--sor_std", type=float, default=3.0)
    ap.add_argument("--ground_pct", type=float, default=0.5, help="percentile of z used as ground level")
    ap.add_argument("--clear", type=float, default=0.3, help="ignore the lowest metres (grass, ground leftovers)")
    a = ap.parse_args()
    out = a.outdir

    # ------------------------------------------------------------------ 1. load + clean
    print("1) loading + outlier removal")
    raw = fu.read_las_xyz(a.input)
    origin = raw.min(axis=0)
    xyz = raw - origin
    keep, md, thr = fu.sor(xyz, a.sor_k, a.sor_std)
    clean = xyz[keep]
    print(f"   points: {len(xyz):,} -> {len(clean):,} (removed {100 * (1 - keep.mean()):.2f} %, kNN-distance threshold {thr:.3f} m)")
    z0 = float(np.percentile(clean[:, 2], a.ground_pct))

    fig = plt.figure(figsize=(14, 5.5))
    ax = fig.add_subplot(121, projection="3d")
    fu.scatter3d(ax, clean, clean[:, 2] - z0, s=0.6, cmap="viridis")
    if (~keep).any():
        ax.scatter(*xyz[~keep].T, s=8, c="red", label=f"removed outliers ({(~keep).sum()})")
        ax.legend(loc="upper left")
    fu.true_scale_3d(ax, xyz); ax.set_title("Raw cloud, removed outliers in red")
    ax = fig.add_subplot(122)
    ax.hist(md, bins=100, color="gray"); ax.axvline(thr, c="r", ls="--", label=f"threshold {thr:.3f} m")
    ax.set_xlabel("mean distance to %d nearest neighbours (m)" % a.sor_k); ax.set_ylabel("count"); ax.legend()
    ax.set_title("Statistical outlier removal")
    fu.savefig(fig, out, "01_outlier_removal.png")

    # ------------------------------------------------------------------ 2. voxelisation
    print("2) voxel downsampling")
    vox = fu.voxelize(clean, a.voxel)
    ctr = vox["centers"]
    print(f"   voxel {a.voxel * 100:.0f} cm: {len(clean):,} points -> {len(ctr):,} occupied voxels "
          f"({100 * len(ctr) / len(clean):.1f} %); grid {tuple(vox['dims'])}")
    print("   voxel centre = origin + (ijk + 0.5) * voxel   -> real-world scale restored")
    fu.write_las(os.path.join(out, "single_tree_voxel_centers.las"), ctr + origin)
    fu.write_las(os.path.join(out, "single_tree_clean.las"), clean + origin)

    fig = plt.figure(figsize=(17, 6))
    for k, (P, t) in enumerate([(clean, f"Cleaned points  (n = {len(clean):,})"),
                                (vox["centroids"], f"Voxel-grid downsampling: centroids (n = {len(ctr):,})"),
                                (ctr, f"Voxel centres, {a.voxel * 100:.0f} cm grid (n = {len(ctr):,})")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        fu.scatter3d(ax, P, P[:, 2] - z0, s=0.8 if k == 0 else 1.5, cmap="viridis")
        fu.true_scale_3d(ax, clean); ax.set_title(t); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    fu.savefig(fig, out, "02_downsampling_comparison.png")

    # true voxel cubes (coarser grid, for illustration only)
    v_ill = max(a.voxel, np.ptp(clean, axis=0).max() / 40)
    vi = fu.voxelize(clean, v_ill)
    grid = np.zeros(tuple(vi["dims"]), dtype=bool)
    grid[tuple(vi["ijk"].T)] = True
    hgrid = np.zeros(grid.shape); hgrid[tuple(vi["ijk"].T)] = vi["centers"][:, 2] - z0
    cols = np.empty(grid.shape + (4,)); cols[grid] = plt.cm.viridis(hgrid[grid] / hgrid.max())
    fig = plt.figure(figsize=(7, 7)); ax = fig.add_subplot(111, projection="3d")
    ax.voxels(grid, facecolors=cols, edgecolor="k", linewidth=0.1)
    ax.set_box_aspect(grid.shape); ax.set_title(f"Voxel cubes (illustration, {v_ill:.2f} m voxels)")
    fu.savefig(fig, out, "03_voxel_cubes.png")

    # ------------------------------------------------------------------ 3. trunk / crown split
    print("3) trunk / crown separation")
    res = {}
    for m in ["otsu_z", "width_jump"]:
        met, det = fu.compute_tree_metrics(clean, z0, a.voxel, m, a.breast_h, a.clear)
        res[m] = (met, det)
        print(f"   {m:<11}: CBH = {met['CBH_m']:.2f} m  ->  stem voxels {det['trunk_mask_vox'].sum():,} / crown voxels {det['crown_mask_vox'].sum():,}")

    hv = ctr[:, 2] - z0
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.5))
    ax = axs[0]
    ax.hist(hv, bins=60, orientation="horizontal", color="gray")
    for m, c in [("otsu_z", "r"), ("width_jump", "b")]:
        ax.axhline(res[m][0]["CBH_m"], c=c, ls="--", label=f"{m}: {res[m][0]['CBH_m']:.2f} m")
    ax.set_xlabel("voxel count"); ax.set_ylabel("height above ground (m)"); ax.set_title("Height histogram of voxels"); ax.legend()
    si = res["width_jump"][1]["split"]
    ax = axs[1]
    if "profile_h" in si:
        ax.plot(si["profile_w"], si["profile_h"], "k-o", ms=3)
        ax.axvline(si["w_thr"], c="b", ls=":", label=f"width threshold {si['w_thr']:.2f} m")
        ax.axvline(si["w_trunk"], c=fu.C_TRUNK, ls=":", label=f"trunk width {si['w_trunk']:.2f} m")
        ax.axhline(res["width_jump"][0]["CBH_m"], c="b", ls="--", label="CBH")
        ax.axhline(res["otsu_z"][0]["CBH_m"], c="r", ls="--", label="Otsu split")
    ax.set_xlabel("horizontal width of slice (m)"); ax.set_ylabel("height above ground (m)"); ax.set_title("Width profile (basis of 'width_jump')"); ax.legend(fontsize=7)
    ax = axs[2]
    P = clean; cm = res["width_jump"][1]["crown_mask_pts"]
    ax.scatter(P[~cm, 0], P[~cm, 2] - z0, s=0.5, c=fu.C_TRUNK, label="trunk (width_jump)")
    ax.scatter(P[cm, 0], P[cm, 2] - z0, s=0.3, c=fu.C_CROWN, label="crown (width_jump)")
    ax.axhline(res["otsu_z"][0]["CBH_m"], c="r", ls="--", label="Otsu split (baseline)")
    ax.set_aspect("equal"); ax.set_xlabel("X (m)"); ax.set_ylabel("height (m)"); ax.set_title("Result: side view"); ax.legend(fontsize=7, markerscale=6)
    fu.savefig(fig, out, "04_trunk_crown_separation.png")

    # ------------------------------------------------------------------ 4. parameters
    print("4) parameters")
    met, det = res[a.method]
    fu.plot_tree_overview(det, met, f"Single tree - {a.method} split, {a.voxel * 100:.0f} cm voxels", out, "05_tree_overview.png")
    df = pd.DataFrame([res[m][0] for m in res])
    df.to_csv(os.path.join(out, "tree_parameters_both_methods.csv"), index=False)
    with open(os.path.join(out, "tree_parameters.json"), "w") as f:
        json.dump({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in met.items()}, f, indent=2)
    print(df.T.to_string(header=[*res.keys()]))

    # ------------------------------------------------------------------ 5. voxel-size sensitivity
    print("5) voxel-size sensitivity")
    rows = [fu.compute_tree_metrics(clean, z0, v, a.method, a.breast_h, a.clear)[0] for v in [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]]
    sd = pd.DataFrame(rows); sd.to_csv(os.path.join(out, "voxel_size_sensitivity.csv"), index=False)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    axs[0].loglog(sd.voxel_m * 100, sd.n_voxels, "o-"); axs[0].set_xlabel("voxel size (cm)"); axs[0].set_ylabel("occupied voxels"); axs[0].set_title("Data reduction")
    axs[1].semilogx(sd.voxel_m * 100, sd.V_canopy_voxel_m3, "o-", label="canopy volume (voxels)")
    axs[1].axhline(sd.V_crown_hull_m3.iloc[0], c="r", ls="--", label="crown volume (convex hull)")
    axs[1].set_xlabel("voxel size (cm)"); axs[1].set_ylabel("m³"); axs[1].set_title("Volume vs. voxel size"); axs[1].legend()
    axs[2].semilogx(sd.voxel_m * 100, sd.CBH_m, "o-", label="CBH"); axs[2].semilogx(sd.voxel_m * 100, sd.TH_m, "s-", label="TH")
    axs[2].set_xlabel("voxel size (cm)"); axs[2].set_ylabel("m"); axs[2].set_title("Heights vs. voxel size"); axs[2].legend()
    fu.savefig(fig, out, "06_voxel_size_sensitivity.png")
    print(f"\nDone. Everything is in ./{out}/")


if __name__ == "__main__":
    main()
