#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "PluginProcessor.h"

#include <array>
#include <memory>

class PianoSSMLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    PianoSSMLookAndFeel();
    void drawButtonBackground(juce::Graphics&, juce::Button&, const juce::Colour&,
                              bool highlighted, bool down) override;
};

class PianoSSMKeyboard final : public juce::Component {
public:
    explicit PianoSSMKeyboard(PianoSSMProcessor& processor);
    ~PianoSSMKeyboard() override;
    void paint(juce::Graphics& g) override;
    void resized() override {}
    void mouseDown(const juce::MouseEvent& event) override;
    void mouseDrag(const juce::MouseEvent& event) override;
    void mouseUp(const juce::MouseEvent& event) override;

private:
    static constexpr int kFirstNote = 21;  // A0
    static constexpr int kLastNote = 108;  // C8
    bool isBlackKey(int note) const noexcept;
    int noteAt(juce::Point<float> point) const noexcept;
    int whiteKeyIndex(int note) const noexcept;
    void setPressedNote(int note);

    PianoSSMProcessor& processor_;
    int pressedNote_ = -1;
};

class PianoSSMStatusPanel final : public juce::Component {
public:
    void setLines(const juce::String& a, const juce::String& b,
                  const juce::String& c, const juce::String& d);
    void paint(juce::Graphics& g) override;

private:
    std::array<juce::String, 4> lines_{{
        "ENGINE  STANDBY", "MIDI  --", "OUTPUT  -inf dB", "RT  --"
    }};
};

class PianoSSMEditor final : public juce::AudioProcessorEditor, private juce::Timer {
public:
    explicit PianoSSMEditor(PianoSSMProcessor& processor);
    ~PianoSSMEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;

private:
    void browseForBank();
    void refreshChoices();
    void applySelection();
    void updateGain();
    void timerCallback() override;
    void refreshTelemetry();

    void showDiagnosticsMenu();
    void showAudioDeviceSettings();
    void chooseMidiDiagnosticFile();
    void startDiagnosticTest();
    void startMidiDiagnosticTest(const juce::File& file);
    void refreshDiagnosticStatus();
    void setDiagnosticUiLocked(bool locked);
    juce::File getDiagnosticRootDirectory() const;

    PianoSSMProcessor& processor_;
    PianoSSMLookAndFeel lookAndFeel_;

    juce::Label titleLabel_;
    juce::Label subtitleLabel_;
    juce::Label bankLabel_;
    juce::Label sizeLabel_;
    juce::Label rateLabel_;
    juce::Label yearLabel_;
    juce::Label channelLabel_;
    juce::Label volumeLabel_;
    juce::Label gainValueLabel_;
    juce::Label statusLabel_;

    juce::ComboBox sizeBox_;
    juce::ComboBox rateBox_;
    juce::ComboBox yearBox_;
    juce::ComboBox channelBox_;
    juce::Slider volumeSlider_;

    juce::TextButton browseButton_{"BROWSE"};
    juce::TextButton applyButton_{"APPLY MODEL"};
    juce::TextButton midiResetButton_{"RELEASE ALL"};
    juce::TextButton diagnosticsButton_{"DIAGNOSTICS"};

    PianoSSMStatusPanel statusPanel_;
    PianoSSMKeyboard keyboard_;
    std::unique_ptr<juce::FileChooser> chooser_;
    std::unique_ptr<juce::FileChooser> midiChooser_;

    juce::File diagnosticRootDirectory_;
    juce::File lastDiagnosticRunDirectory_;
    bool diagnosticExportHandled_ = false;
    bool standaloneMode_ = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PianoSSMEditor)
};
