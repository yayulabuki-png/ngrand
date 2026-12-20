#!/usr/bin/env python3
"""Convert Piano-SSM .pth checkpoints into the native \`.ssmw\` format used by the C++ engine.

No PyTorch is needed: checkpoints are read with tools/pth_reader.py.

The discretisation follows S-Edge_PianoSSM/src/model/ssm.py (SSM.forward, 'abs' stability,
discretize_zoh_norm_angle) exactly:

    ang'      = angle( complex(-|Re(e)|, Im(e)) )   with e = exp(norm + i*angle)      (in-place update in forward)
    z         = exp(norm + i*ang') * step_scale
    Lambda_d  = exp(z)
    B_d       = (Lambda_d - 1) * exp(-(norm + i*ang')) * [B2 | B2_bias]

Layout (all little-endian, every array starts on a 64-byte boundary):
    header  : see HEADER below
    per layer: lamRe[P] lamIm[P] bBiasRe[P] bBiasIm[P]
               Bre[P/8][dInPad][8] Bim[P/8][dInPad][8]   (tile-major: 8 state lanes per input channel)
               Cre[dOutPad][P] CimNeg[dOutPad][P] (CimNeg = -Im(C), so Re(C x) = Cre*xr + CimNeg*xi)
               cBiasRe[dOutPad]
               skip[dOutPad][dInPad]              (only if the layer has a trainable skip)
    heads   : headW[nHeads][headPad] headB[nHeads]
"""
import argparse, hashlib, json, os, re, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pth_reader import load  # noqa: E402

MAGIC = b"PSSMW001"
ARCH_STATE = {"S": 64, "L": 128, "XL": 256}
MIDI_RATE = {16000: 1000, 24000: 1200, 44100: 1764}
YEARS = [2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018]
# constants from the original synth_midi.py (audio de-normalisation)
AUDIO_MEAN = -2.1367119188653305e-05
AUDIO_STD = 0.060498714447021484
LAYER_DIMS = [(88, 88, False), (88, 60, True), (60, 40, True), (40, 20, True)]  # (in, out, skip)
LAYER_KEYS = ["seq_midi.1.seq.0.seq", "seq_midi.2.s5.seq", "seq_midi.3.s5.seq", "seq_midi.4.s5.seq"]
SKIP_KEYS = [None, "seq_midi.2.skipLayer.weight", "seq_midi.3.skipLayer.weight", "seq_midi.4.skipLayer.weight"]


def pad8(n):
    return (n + 7) // 8 * 8


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Writer:
    def __init__(self):
        self.buf = bytearray()

    def align(self):
        while len(self.buf) % 64:
            self.buf.append(0)

    def arr(self, a):
        self.align()
        self.buf += np.ascontiguousarray(a, dtype="<f4").tobytes()


def discretize(sd, key, step_scale, d_in):
    norm = sd[f"{key}.norm"].astype(np.float64)
    angle = sd[f"{key}.angle"].astype(np.float64)
    e = np.exp(norm + 1j * angle)
    e = (-np.abs(e.real)) + 1j * e.imag          # 'abs' stability, as done in SSM.forward
    angle = np.angle(e)
    na = norm + 1j * angle
    z = np.exp(na) * step_scale
    lam = np.exp(z)
    fac = (lam - 1.0) * np.exp(-na)
    B2 = sd[f"{key}.B2"].astype(np.complex128)           # (P, d_in)
    B2b = sd[f"{key}.B2_bias"].astype(np.complex128)     # (P,)
    B = fac[:, None] * B2
    Bb = fac * B2b
    C = sd[f"{key}.C"].astype(np.float64)                # (d_out, P, 2)
    Cb = sd[f"{key}.C_bias"].astype(np.float64)          # (d_out, 2)
    return lam, B, Bb, C, Cb


def convert(pth, out_path):
    name = os.path.basename(pth)
    m = re.match(r"PianoSSM_(S|L|XL)_MH_maestro_all_(\d+)_model\.pth$", name)
    if not m:
        raise ValueError(f"unexpected checkpoint name: {name}")
    arch, sr = m.group(1), int(m.group(2))
    P = ARCH_STATE[arch]
    midi_rate = MIDI_RATE[sr]
    copy_value = sr // midi_rate
    sd = load(pth)

    heads = sorted({int(k.split(".")[1]) for k in sd if k.startswith("year_linear.")})
    n_heads = len(heads)
    assert n_heads == len(YEARS), n_heads

    w = Writer()
    hdr = bytearray(MAGIC)
    hdr += struct.pack("<7I", sr, midi_rate, copy_value, len(LAYER_DIMS), n_heads, P, 0)
    hdr += struct.pack("<2f", AUDIO_MEAN, AUDIO_STD)
    hdr += struct.pack("<10I", *YEARS)
    w.buf += hdr
    layer_info = []
    for li, ((d_in, d_out, has_skip), key, skey) in enumerate(zip(LAYER_DIMS, LAYER_KEYS, SKIP_KEYS)):
        lam, B, Bb, C, Cb = discretize(sd, key, 1.0, d_in)
        assert B.shape == (P, d_in), (B.shape, P, d_in)
        assert C.shape == (d_out, P, 2)
        ip, op = pad8(d_in), pad8(d_out)
        w.arr(lam.real); w.arr(lam.imag); w.arr(Bb.real); w.arr(Bb.imag)
        # tile-major B: [P/8][dInPad][8] so the AVX2 inner loop over input channels streams contiguous memory
        Bre = np.zeros((P, ip)); Bim = np.zeros((P, ip))
        Bre[:, :d_in] = B.real; Bim[:, :d_in] = B.imag
        w.arr(Bre.reshape(P // 8, 8, ip).transpose(0, 2, 1))
        w.arr(Bim.reshape(P // 8, 8, ip).transpose(0, 2, 1))
        Cre = np.zeros((op, P)); Cin = np.zeros((op, P))
        Cre[:d_out] = C[..., 0]; Cin[:d_out] = -C[..., 1]
        w.arr(Cre); w.arr(Cin)
        cb = np.zeros(op); cb[:d_out] = Cb[:, 0]
        w.arr(cb)
        if has_skip:
            sk = np.zeros((op, ip)); sk[:d_out, :d_in] = sd[skey].astype(np.float64)
            w.arr(sk)
        # Slow recurrent poles can make the zero-MIDI startup transient persist for
        # seconds and sound like hiss. Record their decay constants without changing weights.
        radii = np.abs(lam)
        max_radius = float(np.max(radii))
        max_decay_samples = float(-1.0 / np.log(max_radius)) if 0.0 < max_radius < 1.0 else float("inf")
        max_decay_seconds = max_decay_samples / float(sr)
        layer_info.append({
            "d_in": d_in, "d_out": d_out, "skip": has_skip,
            "max_pole_radius": max_radius,
            "max_decay_samples": max_decay_samples,
            "max_decay_seconds": max_decay_seconds,
        })
    hp = pad8(20)
    HW = np.zeros((n_heads, hp)); HB = np.zeros(n_heads)
    for h in heads:
        HW[h, :20] = sd[f"year_linear.{h}.weight"][0]
        HB[h] = sd[f"year_linear.{h}.bias"][0]
    w.arr(HW); w.arr(HB)
    w.align()
    with open(out_path, "wb") as f:
        f.write(w.buf)
    return {
        "name": name[:-len("_model.pth")], "arch": arch, "multi_head": True, "n_heads": n_heads,
        "years": YEARS, "state_size": P, "sample_rate": sr, "midi_rate": midi_rate,
        "frame_samples": copy_value, "layers": layer_info, "audio_mean": AUDIO_MEAN, "audio_std": AUDIO_STD,
        "source_file": name, "source_sha256": sha256(pth), "source_bytes": os.path.getsize(pth),
        "ssmw_file": os.path.basename(out_path), "ssmw_sha256": sha256(out_path),
        "ssmw_bytes": os.path.getsize(out_path), "tensors": len(sd),
        "parameters": int(sum(v.size for v in sd.values())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrained", required=True, help="piano-ssm/pretrained_models directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.pretrained) if f.endswith(".pth"))
    expected_files = {
        f"PianoSSM_{arch}_MH_maestro_all_{sr}_model.pth"
        for arch in ("S", "L", "XL") for sr in (16000, 24000, 44100)
    }
    if set(files) != expected_files:
        missing = sorted(expected_files - set(files))
        extra = sorted(set(files) - expected_files)
        sys.exit(f"checkpoint set mismatch: missing={missing}, extra={extra}")
    inv = []
    for f in files:
        p = os.path.join(a.pretrained, f)
        with open(p, "rb") as fh:
            head = fh.read(64)
        if head.startswith(b"version https://git-lfs"):
            sys.exit(f"{f} is a Git LFS pointer, not a real weight file")
        info = convert(p, os.path.join(a.out, f.replace("_model.pth", ".ssmw")))
        inv.append(info)
        slowest = max(info["layers"], key=lambda item: item["max_decay_seconds"])
        print(f"{info['name']:42s} P={info['state_size']:3d} sr={info['sample_rate']} "
              f"slowest_pole={slowest['max_pole_radius']:.9g} "
              f"tau={slowest['max_decay_seconds']:.3f}s -> {info['ssmw_bytes']} B")
    if len(inv) != 9:
        sys.exit(f"expected 9 converted models, found {len(inv)}")
    with open(os.path.join(a.out, "model_inventory.json"), "w", encoding="utf-8") as fh:
        json.dump({"models": inv}, fh, indent=2)
    print(f"{len(inv)} models converted")


if __name__ == "__main__":
    main()
