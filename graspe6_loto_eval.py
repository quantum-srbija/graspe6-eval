#!/usr/bin/env python3

# https://graphsinspace.net
# https://tigraphs.pmf.uns.ac.rs


from __future__ import annotations

import argparse
import itertools
import random
import sys
import types
from pathlib import Path

import typing as _typing
import typing_extensions as _typing_extensions

if not hasattr(_typing_extensions, "TypeIs"):
    if hasattr(_typing, "TypeIs"):
        _typing_extensions.TypeIs = _typing.TypeIs  # type: ignore[attr-defined]
    else:
        _typing_extensions.TypeIs = _typing.TypeGuard  # type: ignore[attr-defined]

import numpy as np
import pandas as pd

if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined, assignment]

REPO_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "graspe" / "src" / "graspe"
if not REPO_ROOT.is_dir():
    raise SystemExit(
        f"Nedostaje klon graspe: {REPO_ROOT}\n"
        "git clone https://github.com/graphsinspace/graspe.git third_party/graspe"
    )

if "dgl" not in sys.modules:
    _dgl = types.ModuleType("dgl")

    class _DGLGraph:
        pass

    _dgl.DGLGraph = _DGLGraph
    _dgl.from_networkx = lambda *a, **k: None
    sys.modules["dgl"] = _dgl

sys.path.insert(0, str(REPO_ROOT))

import networkx as nx  # noqa: E402
from common.graph import Graph as GraspeGraph  # noqa: E402
from embeddings.base.embedding import Embedding  # noqa: E402
from embeddings.embedding_randw import UnbiasedWalk  # noqa: E402

_DATA = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CSV = _DATA / "loto7hh_4586_k24.csv"
DEFAULT_COMBOS = _DATA / "kombinacijeH_39C7.csv"
SEED = 39

TUNED_DECAY = 0.999
TUNED_DIM = 32
TUNED_PATH_NUMBER = 55
TUNED_PATH_LENGTH = 14
TUNED_NUM_WALKS_UNBIASED = 56
TUNED_WALK_LENGTH_UNBIASED = 14
TUNED_W2V_EPOCHS = 18
# Isto kao graspe2 — za opcionu sedmorku (--predict)
TUNED_W_GRAPH = 0.42
TUNED_W_EMB = 0.58
TUNED_TOP_NODES = 15


def load_draws(csv_path: Path):
    df = pd.read_csv(csv_path, encoding="utf-8")
    cols = [f"Num{i}" for i in range(1, 8)]
    if all(c in df.columns for c in cols):
        use = cols
    else:
        use = list(df.columns[:7])
    draws = []
    for _, row in df.iterrows():
        draws.append(sorted(int(row[c]) for c in use))
    return draws


def dynamic_pair_weights(draws: list[list[int]], decay: float) -> dict[tuple[int, int], float]:
    T = len(draws)
    acc: dict[tuple[int, int], float] = {}
    for t, nums in enumerate(draws):
        w = float(decay) ** (T - 1 - t)
        for u, v in itertools.combinations(nums, 2):
            a, b = (u, v) if u < v else (v, u)
            acc[(a, b)] = acc.get((a, b), 0.0) + w
    return acc


def build_graspe_graph(pair_w: dict[tuple[int, int], float]) -> GraspeGraph:
    G = GraspeGraph()
    for i in range(1, 40):
        G.add_node(i)
    for (u, v), w in pair_w.items():
        if w <= 0:
            continue
        G.add_edge(u, v, weight=w)
        G.add_edge(v, u, weight=w)
    return G


def _to_undirected_nx(G: GraspeGraph) -> nx.Graph:
    return G.to_networkx().to_undirected()


def deepwalk_corpus_nx(
    G_undir: nx.Graph,
    path_number: int,
    path_length: int,
    rng: random.Random,
) -> list[list[str]]:
    nodes = list(G_undir.nodes())
    walks: list[list[str]] = []
    for _ in range(path_number):
        rng.shuffle(nodes)
        for start in nodes:
            walk = [start]
            for _ in range(path_length - 1):
                nbrs = list(G_undir.neighbors(walk[-1]))
                if not nbrs:
                    break
                walk.append(rng.choice(nbrs))
            walks.append([str(x) for x in walk])
    return walks


def _word2vec_from_walks(walks: list[list[str]], dim: int, seed: int) -> dict[int, np.ndarray]:
    import gensim
    from gensim.models import Word2Vec

    major = int(gensim.__version__.split(".")[0])
    workers = 1
    if major >= 4:
        model = Word2Vec(
            walks,
            vector_size=dim,
            window=5,
            min_count=0,
            sg=1,
            workers=workers,
            seed=seed,
            epochs=TUNED_W2V_EPOCHS,
        )
    else:
        model = Word2Vec(
            walks,
            size=dim,
            window=5,
            min_count=0,
            sg=1,
            workers=workers,
            seed=seed,
        )
    wv = model.wv
    out: dict[int, np.ndarray] = {}
    for n in range(1, 40):
        s = str(n)
        out[n] = np.asarray(wv[s], dtype=np.float64) if s in wv else np.zeros(dim, dtype=np.float64)
    return out


def run_deepwalk_nx(
    G: GraspeGraph, dim: int, path_number: int, path_length: int, seed: int
) -> dict[int, np.ndarray]:
    rng = random.Random(seed)
    walks = deepwalk_corpus_nx(_to_undirected_nx(G), path_number, path_length, rng)
    return _word2vec_from_walks(walks, dim, seed)


def _patch_randw_word2vec_epochs() -> None:
    import gensim
    from gensim.models import Word2Vec

    import embeddings.embedding_randw as rw

    def embed_patched(self) -> None:
        rw.Embedding.embed(self)
        walks = self.simulate_walks()
        walks = [list(map(str, w)) for w in walks]
        major = int(gensim.__version__.split(".")[0])
        workers = max(1, int(self._workers))
        if major >= 4:
            model = Word2Vec(
                sentences=walks,
                vector_size=self._d,
                min_count=0,
                sg=1,
                workers=workers,
                seed=int(self._seed),
                epochs=TUNED_W2V_EPOCHS,
            )
        else:
            model = Word2Vec(
                sentences=walks,
                size=self._d,
                min_count=0,
                sg=1,
                workers=workers,
                seed=int(self._seed),
            )
        self._embedding = {}
        for node in self._g.nodes():
            self._embedding[node[0]] = np.asarray(
                model.wv[str(node[0])], dtype=np.float64
            )

    rw.RWEmbBase.embed = embed_patched


_patch_randw_word2vec_epochs()


def run_unbiased_walk(
    G: GraspeGraph, dim: int, num_walks: int, walk_length: int, seed: int
) -> dict[int, np.ndarray]:
    random.seed(seed)
    np.random.seed(seed)
    emb = UnbiasedWalk(
        G,
        d=dim,
        num_walks=num_walks,
        walk_length=walk_length,
        workers=1,
        seed=seed,
    )
    emb.embed()
    return {n: emb[n].copy() for n in range(1, 40)}


def l2_normalize_rows(vecs: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    out = {}
    for k, v in vecs.items():
        n = np.linalg.norm(v)
        out[k] = (v / n).astype(np.float64) if n > 1e-12 else v.copy()
    return out


def ensemble_vectors(
    a: dict[int, np.ndarray], b: dict[int, np.ndarray], dim: int
) -> dict[int, np.ndarray]:
    a_n = l2_normalize_rows(a)
    b_n = l2_normalize_rows(b)
    return {n: (a_n[n] + b_n[n]) / 2.0 for n in range(1, 40)}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pair_scores(
    pair_w: dict[tuple[int, int], float],
    vectors: dict[int, np.ndarray],
    w_graph: float = TUNED_W_GRAPH,
    w_emb: float = TUNED_W_EMB,
) -> dict[tuple[int, int], float]:
    if not pair_w:
        return {}
    mx = max(pair_w.values()) or 1.0
    scores = {}
    for (u, v), w in pair_w.items():
        gnorm = w / mx
        c = cosine(vectors[u], vectors[v])
        scores[(u, v)] = w_graph * gnorm + w_emb * c
    return scores


def best_combo_from_scores(
    scores: dict[tuple[int, int], float],
    top_nodes: int = TUNED_TOP_NODES,
) -> tuple[int, ...]:
    strength = {n: 0.0 for n in range(1, 40)}
    for (u, v), s in scores.items():
        strength[u] += s
        strength[v] += s
    ranked = sorted(range(1, 40), key=lambda x: (-strength[x], x))[:top_nodes]
    best: tuple[int, ...] | None = None
    best_val = -1e18
    for combo in itertools.combinations(sorted(ranked), 7):
        sv = 0.0
        for u, v in itertools.combinations(combo, 2):
            a, b = (u, v) if u < v else (v, u)
            sv += scores.get((a, b), 0.0)
        if sv > best_val or (sv == best_val and best is not None and combo < best):
            best_val = sv
            best = combo
    assert best is not None
    return best


class DictEmbedding(Embedding):
    """Minimalan Embedding iz vektora u dict-u — za `reconstruct` / `get_knng` kao u test_rec_eval."""

    def __init__(self, g: GraspeGraph, d: int, vectors: dict[int, np.ndarray]):
        super().__init__(g, d)
        self._embedding = {
            int(k): np.asarray(v, dtype=np.float64).copy() for k, v in vectors.items()
        }

    def embed(self) -> None:
        return None

    def requires_labels(self) -> bool:
        return False


def _reconstruct_k(G: GraspeGraph) -> int:
    k = int(G.edges_cnt())
    if k % 2 != 0:
        k -= 1
    if k < 2:
        raise SystemExit(f"premalo ivica za reconstruct: edges_cnt={G.edges_cnt()}")
    return k


def pearsonr_xy(x: list[float], y: list[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return float("nan")
    if np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return float("nan")
    m = np.corrcoef(a, b)
    return float(m[0, 1])


def run_reconstruction_metrics(
    G: GraspeGraph,
    vectors: dict[int, np.ndarray],
    dim: int,
    *,
    knng_k: int | None,
    do_lid: bool,
    lid_k: int,
) -> dict[str, float | str]:
    k = _reconstruct_k(G)
    emb = DictEmbedding(G, dim, vectors)
    recg = emb.reconstruct(k, cache_dists=False)

    prec = float(G.link_precision(recg))
    map_avg, map_dict = G.map_value(recg)
    rec_avg, rec_dict = G.recall(recg)
    map_avg = float(map_avg)
    rec_avg = float(rec_avg)

    native_h = G.get_hubness()
    rec_h = recg.get_hubness()
    nodes = sorted(native_h.keys())
    h_vals = [float(native_h[n]) for n in nodes]
    h_rec = [float(rec_h.get(n, 0)) for n in nodes]
    m_vals = [float(map_dict.get(n, 0.0)) for n in nodes]
    r_vals = [float(rec_dict.get(n, 0.0)) for n in nodes]

    avg_h = float(np.mean(h_vals)) if h_vals else 0.0
    map_lo = [m_vals[i] for i in range(len(nodes)) if h_vals[i] <= avg_h]
    map_hi = [m_vals[i] for i in range(len(nodes)) if h_vals[i] > avg_h]
    mean_lo = float(np.mean(map_lo)) if map_lo else float("nan")
    mean_hi = float(np.mean(map_hi)) if map_hi else float("nan")

    out: dict[str, float | str] = {
        "link_precision": prec,
        "map_avg": map_avg,
        "recall_avg": rec_avg,
        "pearson_hub_native_vs_rec": pearsonr_xy(h_vals, h_rec),
        "pearson_hub_vs_map": pearsonr_xy(h_vals, m_vals),
        "pearson_hub_vs_recall": pearsonr_xy(h_vals, r_vals),
        "map_mean_low_hubness": mean_lo,
        "map_mean_high_hubness": mean_hi,
        "recon_edges": float(recg.edges_cnt()),
        "truth_edges": float(G.edges_cnt()),
        "reconstruct_k": float(k),
    }

    if knng_k is not None and knng_k > 0:
        kk = min(int(knng_k), max(1, G.nodes_cnt() - 1))
        kng = emb.get_knng(kk, cache_dists=False)
        if kng is not None:
            km, _ = G.map_value(kng)
            kr, _ = G.recall(kng)
            out["knng_k"] = float(kk)
            out["knng_map_avg"] = float(km)
            out["knng_recall_avg"] = float(kr)

    if do_lid:
        try:
            from evaluation.lid_eval import EmbLIDMLEEstimator

            lk = max(2, min(int(lid_k), G.nodes_cnt() - 1))
            est = EmbLIDMLEEstimator(G, emb, lk)
            est.estimate_lids()
            lids = [float(est.get_lid(n)) for n in nodes]
            out["lid_k"] = float(lk)
            out["lid_mean"] = float(np.mean(lids))
            out["lid_std"] = float(np.std(lids))
            out["pearson_lid_vs_hub"] = pearsonr_xy(lids, h_vals)
            out["pearson_lid_vs_map"] = pearsonr_xy(lids, m_vals)
        except Exception as e:
            out["lid_error"] = str(e)

    return out


def build_vectors(
    G: GraspeGraph,
    embed: str,
    dim: int,
    seed: int,
    path_number: int,
    path_length: int,
    num_walks: int,
    walk_length: int,
) -> tuple[dict[int, np.ndarray], str]:
    if embed == "deepwalk":
        return (
            run_deepwalk_nx(G, dim, path_number, path_length, seed),
            "DeepWalk (NX+W2V)",
        )
    if embed == "unbiased":
        return (
            run_unbiased_walk(G, dim, num_walks, walk_length, seed),
            "UnbiasedWalk",
        )
    v_dw = run_deepwalk_nx(G, dim, path_number, path_length, seed)
    v_ub = run_unbiased_walk(G, dim, num_walks, walk_length, seed)
    return ensemble_vectors(v_dw, v_ub, dim), "Ensemble (DW+UB)"


def main():
    ap = argparse.ArgumentParser(
        description="GRASP loto grupa 6: rekonstrukcija + MAP/recall + hub/LID (offline eval)"
    )
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--combos", type=Path, default=DEFAULT_COMBOS)
    ap.add_argument("--decay", type=float, default=TUNED_DECAY)
    ap.add_argument(
        "--sweep-decay",
        type=str,
        default="",
        help="Opciono: npr. 0.99,0.999,0.9995 — ispiši tabelu metrika po decay",
    )
    ap.add_argument("--dim", type=int, default=TUNED_DIM)
    ap.add_argument(
        "--embed",
        choices=("unbiased", "deepwalk", "ensemble"),
        default="ensemble",
    )
    ap.add_argument("--path-number", type=int, default=TUNED_PATH_NUMBER)
    ap.add_argument("--path-length", type=int, default=TUNED_PATH_LENGTH)
    ap.add_argument("--num-walks", type=int, default=TUNED_NUM_WALKS_UNBIASED)
    ap.add_argument("--walk-length", type=int, default=TUNED_WALK_LENGTH_UNBIASED)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument(
        "--knng-k",
        type=int,
        default=8,
        help="k za get_knng (0 = preskoči)",
    )
    ap.add_argument("--lid-k", type=int, default=8, help="k za EmbLIDMLEEstimator")
    ap.add_argument("--no-lid", action="store_true", help="Bez LID (bez uvoza lid_eval/torch)")
    ap.add_argument(
        "--predict",
        action="store_true",
        help="Ispiši sedmorku (pair_scores + best_combo kao graspe2); inače samo eval metrike",
    )
    ap.add_argument(
        "--top-nodes",
        type=int,
        default=TUNED_TOP_NODES,
        help="Za --predict: koliko najjačih čvorova pre pretrage C(15,7)",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    draws = load_draws(args.csv)
    knng_k = None if args.knng_k <= 0 else args.knng_k

    decays: list[float]
    if args.sweep_decay.strip():
        decays = []
        for part in args.sweep_decay.split(","):
            part = part.strip()
            if part:
                decays.append(float(part))
        if not decays:
            decays = [args.decay]
    else:
        decays = [args.decay]

    print(f"CSV izvučenih: {args.csv.resolve()}")
    print(f"CSV svih komb.: {args.combos.resolve()}  (postoji: {args.combos.is_file()})")
    print(f"Izvlačenja: {len(draws)} | graspe: {REPO_ROOT}")
    print(f"Embed: {args.embed} | dim={args.dim}")

    rows: list[dict[str, float | str]] = []
    for decay in decays:
        pair_w = dynamic_pair_weights(draws, decay)
        G = build_graspe_graph(pair_w)
        vectors, emb_label = build_vectors(
            G,
            args.embed,
            args.dim,
            args.seed,
            args.path_number,
            args.path_length,
            args.num_walks,
            args.walk_length,
        )
        m = run_reconstruction_metrics(
            G,
            vectors,
            args.dim,
            knng_k=knng_k,
            do_lid=not args.no_lid,
            lid_k=args.lid_k,
        )
        m["decay"] = decay
        m["pairs"] = float(len(pair_w))
        m["emb_label"] = emb_label
        if args.predict:
            sc = pair_scores(pair_w, vectors)
            m["pred_combo"] = best_combo_from_scores(sc, top_nodes=args.top_nodes)
        rows.append(m)

    if len(rows) == 1:
        r = rows[0]
        print()
        print(f"decay={r['decay']} | parova={int(r['pairs'])} | {r['emb_label']}")
        print(f"  link_precision  = {r['link_precision']:.6f}")
        print(f"  MAP (avg)       = {r['map_avg']:.6f}")
        print(f"  recall (avg)    = {r['recall_avg']:.6f}")
        print(f"  reconstruct k   = {int(r['reconstruct_k'])} (ivice u RG: {int(r['recon_edges'])})")
        print(
            f"  hub: ρ(native,rec)={r['pearson_hub_native_vs_rec']:.4f} | "
            f"ρ(hub,map)={r['pearson_hub_vs_map']:.4f} | "
            f"ρ(hub,recall)={r['pearson_hub_vs_recall']:.4f}"
        )
        print(
            f"  MAP srednje: nisko-hub={r['map_mean_low_hubness']:.4f} | "
            f"visoko-hub={r['map_mean_high_hubness']:.4f}"
        )
        if knng_k is not None and "knng_map_avg" in r:
            print(
                f"  kNNG k={int(r['knng_k'])}: MAP={r['knng_map_avg']:.6f} | "
                f"recall={r['knng_recall_avg']:.6f}"
            )
        if "lid_mean" in r:
            print(
                f"  LID (k={int(r['lid_k'])}): mean={r['lid_mean']:.4f} std={r['lid_std']:.4f} | "
                f"ρ(lid,hub)={r['pearson_lid_vs_hub']:.4f} | ρ(lid,map)={r['pearson_lid_vs_map']:.4f}"
            )
        if "lid_error" in r:
            print(f"  LID: preskočeno ({r['lid_error']})")
        if args.predict and "pred_combo" in r:
            print()
            print("Predikcija (pair_scores + embedding, kao graspe2):")
            print(list(r["pred_combo"]))
    else:
        print()
        print(
            f"{'decay':>8} {'pairs':>6} {'P@E':>8} {'MAP':>8} {'R':>8} "
            f"{'ρh,m':>8} {'MAPlo':>8} {'MAPhi':>8}"
        )
        for r in rows:
            print(
                f"{float(r['decay']):>8.4f} {int(r['pairs']):>6d} "
                f"{float(r['link_precision']):>8.4f} {float(r['map_avg']):>8.4f} "
                f"{float(r['recall_avg']):>8.4f} {float(r['pearson_hub_vs_map']):>8.4f} "
                f"{float(r['map_mean_low_hubness']):>8.4f} {float(r['map_mean_high_hubness']):>8.4f}"
            )
        if args.predict:
            print()
            print("Predikcija (pair_scores) po decay-u:")
            for r in rows:
                if "pred_combo" in r:
                    print(f"  decay={float(r['decay']):.6g} → {list(r['pred_combo'])}")
    print()


if __name__ == "__main__":
    main()




"""
python3 graspe6_loto_eval.py

Izvlačenja: 4586 | graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embed: ensemble | dim=32

decay=0.999 | parova=741 | Ensemble (DW+UB)
  link_precision  = 1.000000
  MAP (avg)       = 1.000000
  recall (avg)    = 1.000000
  reconstruct k   = 1482 (ivice u RG: 1482)
  hub: ρ(native,rec)=nan | ρ(hub,map)=nan | ρ(hub,recall)=nan
  MAP srednje: nisko-hub=1.0000 | visoko-hub=nan
  kNNG k=8: MAP=1.000000 | recall=0.210526
  LID (k=8): mean=13.3572 std=5.4052 | ρ(lid,hub)=nan | ρ(lid,map)=nan
"""




"""
python3 graspe6_loto_eval.py --sweep-decay 0.995,0.999,0.9995

Izvlačenja: 4586 | graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embed: ensemble | dim=32

   decay  pairs      P@E      MAP        R     ρh,m    MAPlo    MAPhi
  0.9950    741   1.0000   1.0000   1.0000      nan   1.0000      nan
  0.9990    741   1.0000   1.0000   1.0000      nan   1.0000      nan
  0.9995    741   1.0000   1.0000   1.0000      nan   1.0000      nan
"""




"""
python3 graspe6_loto_eval.py --sweep-decay 0.99,0.999,0.9995 --no-lid

Izvlačenja: 4586 | graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embed: ensemble | dim=32

   decay  pairs      P@E      MAP        R     ρh,m    MAPlo    MAPhi
  0.9900    741   1.0000   1.0000   1.0000      nan   1.0000      nan
  0.9990    741   1.0000   1.0000   1.0000      nan   1.0000      nan
  0.9995    741   1.0000   1.0000   1.0000      nan   1.0000      nan
"""




"""
python3 graspe6_loto_eval.py --embed unbiased --no-lid

Izvlačenja: 4586 | graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embed: unbiased | dim=32

decay=0.999 | parova=741 | UnbiasedWalk
  link_precision  = 1.000000
  MAP (avg)       = 1.000000
  recall (avg)    = 1.000000
  reconstruct k   = 1482 (ivice u RG: 1482)
  hub: ρ(native,rec)=nan | ρ(hub,map)=nan | ρ(hub,recall)=nan
  MAP srednje: nisko-hub=1.0000 | visoko-hub=nan
  kNNG k=8: MAP=1.000000 | recall=0.210526
"""




"""
python3 graspe6_loto_eval.py --predict

Izvlačenja: 4586 | graspe: /Users/4c/Desktop/GHQ/third_party/graspe/src/graspe
Embed: ensemble | dim=32

decay=0.999 | parova=741 | Ensemble (DW+UB)
  link_precision  = 1.000000
  MAP (avg)       = 1.000000
  recall (avg)    = 1.000000
  reconstruct k   = 1482 (ivice u RG: 1482)
  hub: ρ(native,rec)=nan | ρ(hub,map)=nan | ρ(hub,recall)=nan
  MAP srednje: nisko-hub=1.0000 | visoko-hub=nan
  kNNG k=8: MAP=1.000000 | recall=0.210526
  LID (k=8): mean=13.3572 std=5.4052 | ρ(lid,hub)=nan | ρ(lid,map)=nan

Predikcija (pair_scores + embedding, kao graspe2):
[8, 10, x, y, z, 34, 39]
"""




################################################################################




"""

DictEmbedding — učitava vektore u Embedding da radi reconstruct(k) (k = edges_cnt, paran broj ako treba skroz za 1).
link_precision, MAP (prosek + po čvoru), recall na rekonstruisanom grafu (kao test_rec_eval.py).
Hub (po ideji hub_focused_eval): Pearson ρ između native hubness i rekonstruisanog hubness; ρ(hub, MAP) i ρ(hub, recall); srednji MAP za čvorove ispod/iznad prosečnog hubness-a.
kNNG (opciono): get_knng → MAP/recall (--knng-k, 0 = isključeno).
LID: evaluation.lid_eval.EmbLIDMLEEstimator — proseak/std LID-a, ρ(LID, hub), ρ(LID, MAP). --no-lid ako ne želiš torch / uvoz lid_eval.
CLI: isti stil kao graspe5 (--embed, --decay, šetnje…), plus --sweep-decay 0.99,0.999,0.9995 za brzu tabelu po decay-u (za podešavanje dinamičkog grafa).



graspe6 je po dizajn samo evaluacija (rekonstrukcija, MAP, hub, LID)

--predict. Isti princip kao graspe2: pair_scores (graf + kosinus embeddinga) → best_combo_from_scores.
(pair_scores + embedding, kao graspe2):“ sa listom od 7 brojeva. Sa --sweep-decay ispisuje se jedna sedmorka po svakom decay-u.

(p oko hub-a je nan jer su na simetričnom digrafu svi in-degree isti — svi „hub“ jednaki; to nije vezano za predikciju.)


Korak 3 iz graspe3_loto_fusion_kom: rekonstrukcija + link_precision / MAP / recall;
hub rezime (hub_focused_eval stil); LID u embed prostoru (lid_eval EmbLIDMLEEstimator).


Eval — --eval on
   link_precision, MAP, recall na undirected vs reconstruct.


Evaluacija, ne nova magija 
(hub_focused_eval.py, lid_eval.py, rekonstrukcija) # nije korišćen u fusionu
MAP, recall, korelacije hubness/LID, link_precision(reconstruct) itd.
→ To je prvenstveno offline izbor: 
koji embedding / koji decay / koji broj šetnji 
daje stabilniju rekonstrukciju dinamičkog grafa 
— tune graspe2/graspe3, ne da direktno „pobedim“ loto. Nije direktno „predikcija“ lotoa.
# nije korišćen u fusionu


Offline metrike kao u graspe-u: **link_precision**, **MAP**, **recall** na rekonstruisanom grafu
(`Embedding.reconstruct`), uprošćeni **hub** rezime (po ideji `evaluation/hub_focused_eval.py`) i
**LID u embedding prostoru** (`evaluation/lid_eval.py` — EmbLIDMLEEstimator).

Namena: porediti **decay / broj šetnji / izvor embeddinga** — šta daje stabilniju rekonstrukciju
dinamičkog grafa za tune graspe2/graspe3; nije direktno „predikcija“ lotoa.

Zahtevi: numpy, pandas, networkx, gensim; **torch** za LID modul (kao u graspe lid_eval).

Podrazumevano **nema** predikcije sedmorke (samo metrike). 
Za sedmorku iz istog embeddinga kao graspe2.
  
"""
