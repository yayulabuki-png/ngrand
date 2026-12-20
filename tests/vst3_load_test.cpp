#include <juce_audio_utils/juce_audio_utils.h>

#include <cmath>
#include <cstdio>

int main(int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI juceInitialiser;
    if (argc < 2) {
        std::fprintf(stderr, "usage: pssm_vst3_load_test <Piano-SSM.vst3 bundle>\\n");
        return 2;
    }

    const juce::File bundle(argv[1]);
    if (!bundle.isDirectory()) {
        std::fprintf(stderr, "VST3 bundle not found: %s\\n",
                     bundle.getFullPathName().toRawUTF8());
        return 2;
    }

    juce::VST3PluginFormat format;
    juce::OwnedArray<juce::PluginDescription> descriptions;
    format.findAllTypesForFile(descriptions, bundle.getFullPathName());
    if (descriptions.isEmpty()) {
        std::fprintf(stderr, "VST3 scan returned no plugin classes for: %s\\n",
                     bundle.getFullPathName().toRawUTF8());
        return 1;
    }

    juce::String error;
    auto instance = format.createInstanceFromDescription(*descriptions[0], 44100.0, 512, error);
    if (instance == nullptr) {
        std::fprintf(stderr, "VST3 instantiation failed: %s\\n", error.toRawUTF8());
        return 1;
    }

    if (!instance->acceptsMidi() || instance->getTotalNumOutputChannels() < 1) {
        std::fprintf(stderr, "VST3 loaded with unexpected MIDI/audio bus capabilities.\\n");
        return 1;
    }

    instance->prepareToPlay(44100.0, 512);
    constexpr int blockSize = 512;
    constexpr int blockCount = 32;
    double squareSum = 0.0;
    size_t sampleCount = 0;

    for (int block = 0; block < blockCount; ++block) {
        juce::AudioBuffer<float> audio(2, blockSize);
        audio.clear();
        juce::MidiBuffer midi;
        if (block == 0)
            midi.addEvent(juce::MidiMessage::noteOn(1, 60, static_cast<juce::uint8>(100)), 0);
        if (block == 20)
            midi.addEvent(juce::MidiMessage::noteOff(1, 60), 0);

        instance->processBlock(audio, midi);
        for (int channel = 0; channel < audio.getNumChannels(); ++channel) {
            const auto* samples = audio.getReadPointer(channel);
            for (int i = 0; i < blockSize; ++i) {
                if (!std::isfinite(samples[i])) {
                    std::fprintf(stderr, "VST3 produced a non-finite output sample.\\n");
                    instance->releaseResources();
                    return 1;
                }
                squareSum += static_cast<double>(samples[i]) * samples[i];
                ++sampleCount;
            }
        }
    }

    instance->releaseResources();
    const double rms = sampleCount > 0
        ? std::sqrt(squareSum / static_cast<double>(sampleCount)) : 0.0;
    if (rms <= 1.0e-6) {
        std::fprintf(stderr,
                     "VST3 instantiated but produced silence (RMS %.3e); bundled model bank may not have loaded.\\n",
                     rms);
        return 1;
    }

    std::printf("[PASS] VST3 scanned, instantiated, accepted MIDI and rendered audio (RMS %.6g).\\n",
                rms);
    return 0;
}
