# Third-party material and licensing

## Piano-SSM weights and algorithm (domdal/piano-ssm)
- Source: https://github.com/domdal/piano-ssm (pinned commit 68dfff3c31d0bbc298b49a9fbd851be63df98ef4)
- Paper: D. Dallinger, M. Bittner, D. Schnoell, M. Wess, A. Jantsch, "Piano-SSM: Diagonal State Space Models for Efficient MIDI-to-Raw Audio Synthesis", DAFx25.
- License: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.
- The `.ssmw` files produced by `tools/convert_models.py` are an adaptation of those weights and therefore
  carry the same license: attribution required, **non-commercial use only**, derivatives must be shared alike.
  Any package that contains the weights (Standalone/VST3 bundle, release ZIP) inherits these terms.
  This matters for any monetisation plan: the bundled pretrained weights cannot be sold or shipped in a
  commercial product under this license.

## S-Edge_PianoSSM (domdal/S-Edge_PianoSSM)
- Apache License 2.0. Used only in CI to run the original PyTorch model for golden reference outputs;
  it is not redistributed in the plug-in.

## Project source code
- The license of this repository's own source code has not been chosen yet.


## JUCE framework
- Version: 9.0.7 (fetched by CMake from the official juce-framework/JUCE repository)
- JUCE is distributed under its applicable commercial licence or AGPLv3. Review the current terms before distributing builds: https://juce.com/legal/juce-9-licence/
