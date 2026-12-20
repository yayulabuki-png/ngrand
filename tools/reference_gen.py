#!/usr/bin/env python3
"""Generate Golden Reference outputs using the original Piano-SSM PyTorch models."""
import argparse, json, os, re, struct, sys
import numpy as np

AUDIO_MEAN = -2.1367119188653305e-05
AUDIO_STD = 0.060498714447021484


def make_roll(frames, seed):
    rng = np.random.default_rng(seed)
    roll = np.zeros((frames, 88), np.float32)
    cur = np.zeros(88, np.float32)
    for f in range(frames):
        if f % 40 == 0:
            cur = np.zeros(88, np.float32)
            for _ in range(int(rng.integers(1, 7))):
                cur[int(rng.integers(10, 70))] = np.float32(0.2 + 0.8 * rng.random())
        roll[f] = cur
    return roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="piano-ssm checkout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=800)
    a = ap.parse_args()
    up = os.path.abspath(a.upstream)
    out_dir = os.path.abspath(a.out)
    os.chdir(up)
    sys.path.insert(0, up)
    import torch
    import src.s_edge as s_edge
    import src.models.PianoSSM as M

    os.makedirs(out_dir, exist_ok=True)
    midi_rate = {16000: 1000, 24000: 1200, 44100: 1764}
    summary = []
    pdir = os.path.join(up, "pretrained_models")
    checkpoint_names = sorted(
        fn for fn in os.listdir(pdir)
        if re.fullmatch(r"PianoSSM_(?:S|L|XL)_MH_maestro_all_(?:16000|24000|44100)_model\.pth", fn)
    )
    expected_names = {
        f"PianoSSM_{arch}_MH_maestro_all_{sr}_model.pth"
        for arch in ("S", "L", "XL") for sr in (16000, 24000, 44100)
    }
    if set(checkpoint_names) != expected_names:
        raise RuntimeError(
            f"expected exactly 9 pinned checkpoints; missing={sorted(expected_names - set(checkpoint_names))}, "
            f"extra={sorted(set(checkpoint_names) - expected_names)}"
        )

    for fn in checkpoint_names:
        m = re.match(r"(PianoSSM_(?:S|L|XL)_MH)_maestro_all_(\d+)_model\.pth$", fn)
        if not m:
            raise RuntimeError(f"unexpected checkpoint name: {fn}")
        cls = getattr(M, m.group(1))
        sr = int(m.group(2))
        model = cls(sample_rate=sr, midi_rate=midi_rate[sr], activation=torch.nn.Tanh(),
                    model_base=s_edge, n_instruments=10, step_scale=1.0)
        checkpoint = torch.load(os.path.join(pdir, fn), map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint)
        model.cpu()
        model.eval()
        roll = make_roll(a.frames, 4242)
        head = 3
        with torch.no_grad():
            out = model({"midi": torch.from_numpy(roll)[None], "year": torch.tensor([head])})["audio"]
        out = out.squeeze().cpu().numpy().astype(np.float32)
        copy = sr // midi_rate[sr]
        if out.shape != (a.frames * copy,):
            raise RuntimeError(f"{fn}: unexpected golden output shape {out.shape}, expected {(a.frames * copy,)}")
        name = fn[: -len("_model.pth")]
        with open(os.path.join(out_dir, name + ".golden.bin"), "wb") as f:
            f.write(struct.pack("<3I", a.frames, head, copy))
            f.write(roll.astype("<f4").tobytes())
            f.write(out.astype("<f4").tobytes())
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))

        # Generate a 3-second zero-MIDI reference from the original PyTorch model.
        # Comparing this with C++ idle rendering tells whether startup hiss belongs
        # to the pretrained model or is introduced by the native conversion/kernel.
        idle_frames = 3 * midi_rate[sr]
        idle_roll = np.zeros((1, idle_frames, 88), dtype=np.float32)
        with torch.no_grad():
            idle_audio = model({"midi": torch.from_numpy(idle_roll),
                                "year": torch.tensor([head])})["audio"]
        idle_audio = idle_audio.squeeze().cpu().numpy().astype(np.float32)
        # Match Synth::process(): the application de-normalises model output before
        # delivering it to the host. The stored reference must use that same scale.
        idle_audio = idle_audio * np.float32(AUDIO_STD) + np.float32(AUDIO_MEAN)
        expected_idle_samples = idle_frames * copy
        if idle_audio.shape != (expected_idle_samples,):
            raise RuntimeError(f"{fn}: unexpected idle output shape {idle_audio.shape}, expected {(expected_idle_samples,)}")
        with open(os.path.join(out_dir, name + ".idle.golden.bin"), "wb") as f:
            f.write(struct.pack("<3I", idle_frames, head, copy))
            f.write(idle_audio.astype("<f4").tobytes())

        idle64 = idle_audio.astype(np.float64)
        idle_mean = float(np.mean(idle64))
        idle_centered = idle64 - idle_mean
        idle_rms = float(np.sqrt(np.mean(idle64 * idle64)))
        idle_diff_rms = float(np.sqrt(np.mean(np.diff(idle64) ** 2)))
        idle_power = np.abs(np.fft.rfft(idle_centered)) ** 2
        idle_power = idle_power[1:] + 1e-300  # exclude DC when estimating spectral flatness
        idle_flatness = float(np.exp(np.mean(np.log(idle_power))) / np.mean(idle_power))

        summary.append({"model": name, "frames": a.frames, "head": head,
                        "samples": int(out.size), "rms": rms,
                        "idle_seconds": 3, "idle_rms": idle_rms,
                        "idle_mean": idle_mean, "idle_diff_rms": idle_diff_rms,
                        "idle_spectral_flatness": idle_flatness})
        print(f"{name:42s} samples={out.size} rms={rms:.4f} "
              f"idle_rms={idle_rms:.9g} idle_peak={float(np.max(np.abs(idle64))):.9g} "
              f"idle_flatness={idle_flatness:.6g}")

    if len(summary) != 9:
        raise RuntimeError(f"expected 9 Golden Reference files, generated {len(summary)}")
    with open(os.path.join(out_dir, "golden_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{len(summary)} golden files written (torch {torch.__version__})")


if __name__ == "__main__":
    main()
