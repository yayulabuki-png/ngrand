# Standalone diagnostic capture

The Standalone editor has a DIAGNOSTICS menu. Run the full 10-second test with the model and host sample rate you want to investigate.

The app writes each run into:

    PianoSSM_Diagnostics/Run_YYYYMMDD_HHMMSS/

The PianoSSM_Diagnostics folder is created beside Piano-SSM.exe. The run folder contains:

- audio_capture_float32_stereo.wav: actual audio callback output, post-resampler and post-master-gain, stored as 32-bit float stereo at the active host rate.
- diagnostic_report.json: build, OS, CPU, selected model, gain, callback timing and audio-signal measurements.
- callback_metrics.csv: one row per callback with block size, callback duration, deadline budget, load, neural-network time, resampler time and MIDI event count.
- README_KO_EN.txt: capture sequence and file descriptions.

The test keeps the existing model, model sample rate, master gain and audio device settings. It begins with two seconds of no MIDI, then plays low/middle/high notes and a chord, followed by a release tail. Do not change the audio device, sample rate, model or volume while it runs.

The WAV is captured from the plugin's digital output inside the Standalone audio callback. It is upstream of the Windows audio driver and DAC, so it does not include analogue speaker output or downstream Windows/device processing. LATE is recorded as callback wall-time exceeding that block's nominal duration; it is not a driver XRUN counter.

The report also records the active audio backend and output-device name, device sample rate, device buffer size, active output channel names, and an `audio_device_setup.xml` snapshot when the Standalone host exposes that information.
