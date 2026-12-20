#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "PluginProcessor.h"

#include <memory>

class PianoSSMKeyboard final : public juce::Component {
public:
    explicit PianoSSMKeyboard(PianoSSMProcessor& processor);
    void paint(juce::Graphics& g) override;
    void resized() override {}
    void mouseDown(const juce::MouseEvent& event) override;
    void mouseDrag(const juce::MouseEvent& event) override;
    void mouseUp(const juce::MouseEvent& event) override;

private:
    static constexpr int kFirstNote = 48; // C3
    static constexpr int kLastNote = 84;  // C6
    bool isBlackKey(int note) const noexcept;
    int noteAt(juce::Point<float> point) const noexcept;
    int whiteKeyIndex(int note) const noexcept;
    void setPressedNote(int note);

    PianoSSMProcessor& processor_;
    int pressedNote_ = -1;
};

class PianoSSMEditor final : public juce::AudioProcessorEditor {
public:
    explicit PianoSSMEditor(PianoSSMProcessor& processor);
    ~PianoSSMEditor() override = default;

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void browseForBank();
    void refreshChoices();
    void applySelection();

    PianoSSMProcessor& processor_;
    juce::Label titleLabel_;
    juce::Label bankLabel_;
    juce::Label sizeLabel_;
    juce::Label rateLabel_;
    juce::Label yearLabel_;
    juce::Label statusLabel_;
    juce::ComboBox sizeBox_;
    juce::ComboBox rateBox_;
    juce::ComboBox yearBox_;
    juce::TextButton browseButton_{"Load Model Bank"};
    juce::TextButton applyButton_{"Apply Selection"};
    PianoSSMKeyboard keyboard_;
    std::unique_ptr<juce::FileChooser> chooser_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PianoSSMEditor)
};
