# Stage-2 Cell 5: Real Clinical Retinal Datasets (DRIVE / STARE / CHASE_DB1) & Real-Mask Poiseuille Eval
import os, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from huggingface_hub import snapshot_download

os.environ["HF_HUB_DISABLE_XET"] = "1"
REAL_DIR = Path("/content/real_retinal")
REAL_DIR.mkdir(parents=True, exist_ok=True)

HF_COHORTS = {
    "DRIVE": "Zomba/DRIVE-digital-retinal-images-for-vessel-extraction",
    "STARE": "Zomba/STARE-structured-analysis-of-the-retina",
    "CHASE_DB1": "Zomba/CHASE_DB1-retinal-dataset",
}

def extract_mask_graph(mask_bool: np.ndarray, label: str, max_nodes: int = 24) -> nx.DiGraph:
    dist_map = distance_transform_edt(mask_bool)
    skel = skeletonize(mask_bool)
    ys, xs = np.nonzero(skel)
    h, w = mask_bool.shape
    G = nx.DiGraph(cohort=label, source_type="real_manual_mask")
    if len(xs) < 8:
        return G
    order = np.argsort(xs)
    step = max(1, len(order) // max_nodes)
    sel = order[::step]
    prev = []
    for k, idx in enumerate(sel):
        nx_, ny_ = float(xs[idx]) / max(w - 1, 1), float(ys[idx]) / max(h - 1, 1)
        r_um = max(4.0, float(dist_map[ys[idx], xs[idx]]) * (1000.0 / max(w, 1)))
        G.add_node(k, x=nx_, y=ny_, r_um=r_um)
        if prev:
            p = min(prev[-5:], key=lambda pid: math.hypot(G.nodes[pid]["x"] - nx_, G.nodes[pid]["y"] - ny_))
            len_m = max(1e-5, math.hypot(G.nodes[p]["x"] - nx_, G.nodes[p]["y"] - ny_) * 1e-3)
            G.add_edge(p, k, len_m=len_m, r_um=r_um)
        prev.append(k)
    return G

real_audit, real_graphs = [], {}
for cname, repo in HF_COHORTS.items():
    try:
        dest = REAL_DIR / cname
        p = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest), ignore_patterns=["*.lock"])
        files = sorted([f for f in Path(p).rglob("*") if f.is_file() and f.suffix.lower() in {".png", ".tif", ".tiff", ".gif", ".jpg", ".bmp", ".parquet"}])
        print(f"[{cname}] downloaded {len(files)} files")
        real_audit.append({"cohort": cname, "repo": repo, "files_found": len(files), "status": "downloaded"})

        sample_m = None
        mask_files = [f for f in files if any(k in f.name.lower() for k in ("mask", "manual", "1st", "label", "seg", "ho"))]
        img_files = [f for f in files if f.suffix.lower() in {".gif", ".png", ".tif", ".jpg"}]
        if mask_files and mask_files[0].suffix.lower() != ".parquet":
            sample_m = np.array(Image.open(mask_files[0]).convert("L")) > 127
        elif img_files:
            sample_m = np.array(Image.open(img_files[0]).convert("L")) > 127
        else:
            # Parquet-wrapped HF dataset fallback
            pq_files = [f for f in files if f.suffix.lower() == ".parquet"]
            if pq_files:
                df_pq = pd.read_parquet(pq_files[0])
                print(f"  [{cname}] parquet columns: {list(df_pq.columns)} rows={len(df_pq)}")
                import io
                for col in df_pq.columns:
                    if any(k in col.lower() for k in ("mask", "label", "manual", "seg", "image")):
                        val = df_pq[col].iloc[0]
                        raw_b = val["bytes"] if isinstance(val, dict) and "bytes" in val else (val if isinstance(val, (bytes, bytearray)) else None)
                        if raw_b is not None:
                            sample_m = np.array(Image.open(io.BytesIO(raw_b)).convert("L")) > 127
                            break
        if sample_m is not None:
            G_real = extract_mask_graph(sample_m, cname)
            real_graphs[cname] = (G_real, sample_m)
            print(f"  -> Real graph: {G_real.number_of_nodes()} nodes, {G_real.number_of_edges()} edges")
    except Exception as exc:
        print(f"[{cname}] note: {type(exc).__name__}: {exc}")
        real_audit.append({"cohort": cname, "repo": repo, "files_found": 0, "status": f"error:{type(exc).__name__}"})

pd.DataFrame(real_audit).to_csv(f"{WORK_DIR}/tables/OUT-08_real_retinal_fetch_audit.csv", index=False)

if real_graphs:
    n_c = len(real_graphs)
    fig, axes = plt.subplots(2, n_c, figsize=(4.2 * n_c, 6.4), squeeze=False)
    for j, (cname, (G_r, m_r)) in enumerate(real_graphs.items()):
        axes[0, j].imshow(m_r, cmap="gray")
        axes[0, j].set_title(f"{cname} Real Mask")
        axes[0, j].axis("off")
        axes[1, j].set_xlim(0, 1); axes[1, j].set_ylim(1, 0)
        for u, v, d in G_r.edges(data=True):
            axes[1, j].plot([G_r.nodes[u]["x"], G_r.nodes[v]["x"]],
                            [G_r.nodes[u]["y"], G_r.nodes[v]["y"]],
                            color="#0284c7", lw=max(1.0, d["r_um"] / 8.0))
        axes[1, j].set_title(f"{cname} Skeleton Graph (E={G_r.number_of_edges()})")
    plt.tight_layout()
    plt.savefig(f"{WORK_DIR}/figures/OUT-03_real_retinal_masks_to_graphs.png", dpi=300)
    plt.close()
    print("Saved OUT-03_real_retinal_masks_to_graphs.png")
