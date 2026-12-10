"""Phase 4: SynthSeg 2.0 automated QC scores computed in a separate process (run with Tools/synthseg_env python).

Why: SynthSeg_predict.py builds segmentation + parcellation + QC as one TensorFlow graph. On a machine with
~16 GB RAM (about 6-7 GB free) the combined graph and the robust + QC graph abort with an out-of-memory error. Here only the official QC
regressor (Tools/SynthSeg/models/synthseg_qc_2.0.h5, unchanged weights, unchanged 224^3 input) is built, and it is fed with
the SynthSeg segmentation already saved by SynthSeg_predict.py.

The input pipeline replicates SynthSeg/predict_synthseg.py (build_model, MakeShape) exactly:
argmax index map -> crop/pad to 224^3 around voxels whose index is not 0 and not 24 (as in the official code) ->
index -> FreeSurfer label -> QC class -> one-hot -> QC encoder -> spatial mean; scores = classes 1..8 clipped to [0, 1].
Difference from the official run: the official QC sees the raw network argmax; here the saved segmentation is used,
after SynthSeg's own post-processing (largest-component / topology cleanup). Cortical parcels (1000s/2000s) are mapped
back to cortex (3/42). This difference is documented in the report.
Usage: python phase4_synthseg_qc.py <seg.nii.gz> <out.csv>
"""
import os
import sys

import numpy as np

ROOT = os.environ.get("MRI_EXPLORER_ROOT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HOME = os.path.join(ROOT, "Tools", "SynthSeg")
sys.path.insert(0, HOME)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import nibabel as nib  # noqa: E402
import tensorflow as tf  # noqa: E402
import h5py  # noqa: E402

LAB = os.path.join(HOME, "data", "labels_classes_priors")
MODEL = os.path.join(HOME, "models", "synthseg_qc_2.0.h5")
SHAPE = 224


def qc_forward(x, n_qc):
    """Eager, layer-by-layer forward pass of the official QC regressor (same layers and weights as
    ext/neuron/models.conv_enc(nb_levels=4, nb_conv_per_level=2, conv_size=5, nb_features=24, feat_mult=2,
    activation='relu', batch_norm=-1, use_residuals=True, name='qc') + qc_maxpool_3 + two 5^3 convs + spatial mean).
    Running the identical graph through Keras predict() aborted on this Windows TensorFlow 2.2 build; single eager ops
    do not, and intermediates are released between layers."""
    f = h5py.File(MODEL, "r")

    def w(name, key):
        g = f[name][name]
        return tf.constant(g[key + ":0"][()])

    def conv(t, name, act):
        y = tf.nn.conv3d(t, w(name, "kernel"), [1] * 5, "SAME") + w(name, "bias")
        return tf.nn.relu(y) if act else y

    t = tf.constant(x)
    for lvl in range(4):
        first = t
        c = conv(t, "qc_conv_downarm_%d_0" % lvl, True)
        c = conv(c, "qc_conv_downarm_%d_1" % lvl, False)
        nin, nout = first.shape[-1], c.shape[-1]
        add = conv(first, "qc_expand_down_merge_%d" % lvl, True) if (nin > 1 and nout > 1 and nin != nout) else first
        del first
        t = tf.nn.relu(add + c); del add, c
        bn = "qc_bn_down_%d" % lvl
        t = (t - w(bn, "moving_mean")) / tf.sqrt(w(bn, "moving_variance") + 1e-3) * w(bn, "gamma") + w(bn, "beta")
        if lvl < 3:
            t = tf.nn.max_pool3d(t, 2, 2, "SAME")
    t = tf.nn.max_pool3d(t, 2, 2, "SAME")
    t = conv(t, "qc_final_conv_0", True)
    t = conv(t, "qc_final_conv_1", True)
    return np.squeeze(tf.reduce_mean(t, axis=[1, 2, 3]).numpy())


def main(seg_path, out_csv):
    raw_seg = np.load(os.path.join(LAB, "synthseg_segmentation_labels_2.0.npy"))
    labels_seg, uidx = np.unique(raw_seg, return_index=True)
    labels_qc = np.load(os.path.join(LAB, "synthseg_qc_labels_2.0.npy"))[uidx]
    names_qc = np.load(os.path.join(LAB, "synthseg_qc_names_2.0.npy"))[uidx]
    n_qc = len(np.unique(labels_qc))

    seg = np.asarray(nib.load(seg_path).dataobj).astype(int)
    seg[(seg >= 1000) & (seg < 2000)] = 3
    seg[seg >= 2000] = 42
    lut = {int(l): i for i, l in enumerate(labels_seg)}
    idx = np.vectorize(lambda v: lut.get(int(v), 0))(seg)

    # MakeShape (official logic): bounding box of index not in {0, 24}, expanded/retracted to SHAPE around its centre
    shape = np.array(idx.shape)
    pts = np.argwhere((idx != 0) & (idx != 24))
    mn = np.maximum(pts.min(0), 0); mx = np.minimum(pts.max(0) + 1, shape)
    inter = mx - mn
    mn = mn - np.ceil((SHAPE - inter) / 2).astype(int); mx = mx + np.floor((SHAPE - inter) / 2).astype(int)
    tmn = np.maximum(mn, 0); tmx = np.minimum(mx, shape)
    x = idx[tmn[0]:tmx[0], tmn[1]:tmx[1], tmn[2]:tmx[2]]
    pad_lo = tmn - mn; pad_hi = mx - tmx
    x = np.pad(x, [(int(a), int(b)) for a, b in zip(pad_lo, pad_hi)])
    assert x.shape == (SHAPE,) * 3, x.shape

    qc_lab = labels_qc[labels_seg.searchsorted(labels_seg[x])]          # index -> FS label -> QC class
    onehot = np.eye(n_qc, dtype=np.float32)[qc_lab][None]

    score = np.clip(qc_forward(onehot, n_qc)[1:], 0, 1)

    order = [names_qc[list(labels_qc).index(c)] for c in range(1, n_qc)]
    with open(out_csv, "w") as f:
        f.write("subject," + ",".join(order) + "\n")
        f.write(os.path.basename(seg_path) + "," + ",".join("%.4f" % s for s in score) + "\n")
    print(dict(zip(order, np.round(score, 4))))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
