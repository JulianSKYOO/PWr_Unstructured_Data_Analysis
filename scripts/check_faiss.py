"""FAISS IndexFlatIP vs numpy on the notebook's embeddings, in a torch-free process (macOS OpenMP clash)."""
import sys
from pathlib import Path
import numpy as np
import faiss

d = Path(sys.argv[1])
E, Q, I_np = (np.load(d / f"check_{x}.npy") for x in ("E", "Q", "I"))
index = faiss.IndexFlatIP(E.shape[1]); index.add(E)
S_f, I_f = index.search(Q, I_np.shape[1])
S_np = np.take_along_axis(Q @ E.T, I_np, axis=1)
print(f"faiss {faiss.__version__}: same neighbours {(I_f == I_np).mean():.3f}, max |Δscore| {np.abs(S_f - S_np).max():.2e}")
