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



def write_float_wav(path, samples, sample_rate):
    """Write mono IEEE-float32 WAV without introducing an integer quantisation step."""
    payload = np.asarray(samples, dtype="<f4").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, sample_rate,
                                       sample_rate * 4, 4, 32))
        f.write(b"data" + struct.pack("<I", len(payload)) + payload)


def save_audio_reference(path, samples, head, frame_samples, note_off_sample):
    samples = np.asarray(samples, dtype="<f4")
    with open(path, "wb") as f:
        f.write(struct.pack("<4I", samples.size, head, frame_samples, note_off_sample))
        f.write(samples.tobytes())


def audio_band_metrics(samples, sample_rate, active_samples):
    x = np.asarray(samples[:active_samples], dtype=np.float64)
    if x.size < 32:
        return {"rms": 0.0, "peak": 0.0, "upper_band_ratio": 0.0, "upper_band_flatness": 0.0}
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    window = np.hanning(x.size)
    nfft = 1 << int(np.ceil(np.log2(x.size)))
    power = np.abs(np.fft.rfft(x * window, n=nfft)) ** 2
    freq = np.fft.rfftfreq(nfft, d=1.0 / sample_rate)
    upper = (freq >= 0.40 * sample_rate) & (freq <= 0.48 * sample_rate)
    p = power[upper] + 1e-300
    total = float(np.sum(power[1:])) + 1e-300
    upper_ratio = float(np.sum(power[upper]) / total)
    flatness = float(np.exp(np.mean(np.log(p))) / np.mean(p)) if p.size else 0.0
    return {
        "rms": rms,
        "peak": peak,
        "upper_band_ratio": upper_ratio,
        "upper_band_flatness": flatness,
    }


def render_steady_initial_note(model, midi_roll, head, torch):
    """Render from the zero-MIDI fixed point using the upstream associative scan.

    This independently reconstructs the initial state used by the production C++
    synth, rather than using the upstream model's default all-zero recurrent state.
    """
    from src.model.associative_scan import associative_scan, binary_operator

    def converted_weights(ssm):
        norm = ssm.norm.detach().cpu().numpy().astype(np.float64)
        angle = ssm.angle.detach().cpu().numpy().astype(np.float64)
        eig = np.exp(norm + 1j * angle)
        eig = (-np.abs(eig.real)) + 1j * eig.imag
        stable_angle = np.angle(eig)
        norm_angle = norm + 1j * stable_angle
        lam = np.exp(np.exp(norm_angle) * float(ssm.step_scale))
        factor = (lam - 1.0) * np.exp(-norm_angle)

        b2 = ssm.B2.detach().cpu().numpy().astype(np.complex128)
        b2_bias = ssm.B2_bias.detach().cpu().numpy().astype(np.complex128)
        b = (factor[:, None] * b2).astype(np.complex64)
        b_bias = (factor * b2_bias).astype(np.complex64)
        lam = lam.astype(np.complex64)

        c_pair = ssm.C.detach().cpu().numpy().astype(np.float32)
        cb_pair = ssm.C_bias.detach().cpu().numpy().astype(np.float32)
        c = (c_pair[..., 0] + 1j * c_pair[..., 1]).astype(np.complex64)
        cb = (cb_pair[..., 0] + 1j * cb_pair[..., 1]).astype(np.complex64)

        return (
            torch.from_numpy(lam),
            torch.from_numpy(b),
            torch.from_numpy(b_bias),
            torch.from_numpy(c),
            torch.from_numpy(cb),
        )

    # MIMOSSMLayer(SSM -> tanh -> /sqrt(2)), then three residual SequenceLayers.
    modules = [(model.seq_midi[1].seq[0].seq, None)]
    modules.extend((model.seq_midi[i].s5.seq, model.seq_midi[i]) for i in (2, 3, 4))

    with torch.no_grad():
        active_input = torch.from_numpy(midi_roll).to(dtype=torch.float32)
        active_input = active_input.repeat_interleave(
            model.sample_rate // midi_roll.shape[1] if False else 1, dim=1
        ).squeeze(0)
        idle_input = torch.zeros(88, dtype=torch.float32)
        scale = 1.0 / np.sqrt(2.0)

        # The caller replaces this initial input with the sample-rate-expanded MIDI
        # sequence before entering the per-layer scan.
        for ssm, sequence_layer in modules:
            lam, b, b_bias, c, c_bias = converted_weights(ssm)

            idle_bu = idle_input.to(torch.complex64) @ b.T + b_bias
            equilibrium_state = idle_bu / (1.0 - lam)

            bu = active_input.to(torch.complex64) @ b.T + b_bias
            bu[0] = bu[0] + lam * equilibrium_state
            transition = lam.unsqueeze(0).expand(bu.shape[0], -1)
            _, states = associative_scan(binary_operator, (transition, bu), axis=0)

            projected = (states @ c.T + c_bias).real
            idle_projected = (equilibrium_state @ c.T + c_bias).real
            active_output = torch.tanh(projected)
            idle_output = torch.tanh(idle_projected)

            if sequence_layer is not None:
                skip_weight = sequence_layer.skipLayer.weight.detach().cpu()
                active_output = active_output + active_input @ skip_weight.T
                idle_output = idle_output + idle_input @ skip_weight.T

            active_input = active_output * scale
            idle_input = idle_output * scale

        head_layer = model.year_linear[head]
        active_raw = head_layer(active_input).squeeze(-1)
        idle_raw = head_layer(idle_input).reshape(())
        audio = (active_raw - idle_raw) * np.float32(AUDIO_STD)
        return audio.detach().cpu().numpy().astype(np.float32)


def generate_held_note_references(model, model_name, head, sample_rate, midi_rate,
                                 copy_factor, output_dir, torch):
    held_frames = midi_rate // 4
    total_frames = held_frames * 2
    note_off_sample = held_frames * copy_factor
    total_samples = total_frames * copy_factor

    roll = np.zeros((1, total_frames, 88), dtype=np.float32)
    roll[0, :held_frames, 60 - 21] = np.float32(100.0 / 127.0)
    with torch.no_grad():
        raw = model({
            "midi": torch.from_numpy(roll),
            "year": torch.tensor([head]),
        })["audio"].squeeze().cpu().numpy().astype(np.float32)

    raw_audio = raw * np.float32(AUDIO_STD) + np.float32(AUDIO_MEAN)
    if raw_audio.shape != (total_samples,):
        raise RuntimeError(
            f"{model_name}: held-note output shape {raw_audio.shape}, expected {(total_samples,)}"
        )

    # Expand the 88-channel MIDI frame sequence to the model's audio-rate samples.
    sample_roll = np.repeat(roll, copy_factor, axis=1)
    steady_audio = render_steady_initial_note(model, sample_roll, head, torch)
    if steady_audio.shape != (total_samples,):
        raise RuntimeError(
            f"{model_name}: steady held-note output shape {steady_audio.shape}, expected {(total_samples,)}"
        )

    save_audio_reference(
        os.path.join(output_dir, model_name + ".held.raw.golden.bin"),
        raw_audio, head, copy_factor, note_off_sample
    )
    save_audio_reference(
        os.path.join(output_dir, model_name + ".held.steady.golden.bin"),
        steady_audio, head, copy_factor, note_off_sample
    )
    write_float_wav(os.path.join(output_dir, model_name + ".held.pytorch-raw.wav"),
                    raw_audio, sample_rate)
    write_float_wav(os.path.join(output_dir, model_name + ".held.pytorch-steady.wav"),
                    steady_audio, sample_rate)

    return {
        "note": 60,
        "velocity": 100,
        "head": head,
        "note_duration_seconds": 0.25,
        "total_seconds": 0.5,
        "raw_zero_state": audio_band_metrics(raw_audio, sample_rate, note_off_sample),
        "steady_state": audio_band_metrics(steady_audio, sample_rate, note_off_sample),
    }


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

        held_metrics = generate_held_note_references(
            model, name, head, sr, midi_rate[sr], copy, out_dir, torch
        )
        print(f"  held C4: raw_rms={held_metrics['raw_zero_state']['rms']:.7g} "
              f"steady_rms={held_metrics['steady_state']['rms']:.7g} "
              f"steady_upper_band_ratio={held_metrics['steady_state']['upper_band_ratio']:.5g} "
              f"steady_upper_band_flatness={held_metrics['steady_state']['upper_band_flatness']:.5g}")

        summary.append({"model": name, "frames": a.frames, "head": head,
                        "samples": int(out.size), "rms": rms,
                        "idle_seconds": 3, "idle_rms": idle_rms,
                        "idle_mean": idle_mean, "idle_diff_rms": idle_diff_rms,
                        "idle_spectral_flatness": idle_flatness,
                        "held_note": held_metrics})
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
