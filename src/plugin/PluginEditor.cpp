#include "PluginEditor.h"

#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>

#include <algorithm>
#include <cmath>

#if JUCE_WINDOWS
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#endif

namespace {
const juce::Colour kBackground{0xff09111a};
const juce::Colour kPanel{0xff111d29};
const juce::Colour kPanelRaised{0xff172635};
const juce::Colour kBorder{0xff263a4b};
const juce::Colour kText{0xffe8f0f5};
const juce::Colour kMuted{0xff8da2b2};
const juce::Colour kAccent{0xff59d7c3};
const juce::Colour kAccentDim{0xff246b69};

juce::String midiNoteName(int note) {
    static constexpr const char* names[] = {
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"
    };
    return juce::String(names[note % 12]) + juce::String(note / 12 - 1);
}

juce::String rateName(int rate) {
    return rate <= 0 ? "--" : juce::String(rate / 1000.0, 1) + " kHz";
}

void styleLabel(juce::Label& label, const juce::String& text,
                float fontSize, juce::Colour colour, bool bold = false) {
    label.setText(text, juce::dontSendNotification);
    label.setFont(juce::Font(fontSize, bold ? juce::Font::bold : juce::Font::plain));
    label.setColour(juce::Label::textColourId, colour);
    label.setJustificationType(juce::Justification::centredLeft);
}

juce::File standaloneExecutableFolder() {
#if JUCE_WINDOWS
    std::array<wchar_t, 32768> path{};
    const DWORD length = GetModuleFileNameW(nullptr, path.data(),
                                            static_cast<DWORD>(path.size()));
    if (length > 0 && length < path.size())
        return juce::File(juce::String(path.data())).getParentDirectory();
#endif
    return juce::File::getSpecialLocation(juce::File::currentApplicationFile)
        .getParentDirectory();
}
}

PianoSSMLookAndFeel::PianoSSMLookAndFeel() {
    setColour(juce::Label::textColourId, kText);
    setColour(juce::ComboBox::backgroundColourId, kPanelRaised);
    setColour(juce::ComboBox::textColourId, kText);
    setColour(juce::ComboBox::outlineColourId, kBorder);
    setColour(juce::ComboBox::arrowColourId, kAccent);
    setColour(juce::PopupMenu::backgroundColourId, kPanelRaised);
    setColour(juce::PopupMenu::textColourId, kText);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, kAccentDim);
    setColour(juce::PopupMenu::highlightedTextColourId, juce::Colours::white);
    setColour(juce::Slider::thumbColourId, kAccent);
    setColour(juce::Slider::trackColourId, kAccent);
    setColour(juce::Slider::backgroundColourId, juce::Colour(0xff263746));
    setColour(juce::TextButton::textColourOffId, kText);
    setColour(juce::TextButton::textColourOnId, kText);
    setColour(juce::TextButton::buttonColourId, kPanelRaised);
}

void PianoSSMLookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                                const juce::Colour& background,
                                                bool highlighted, bool down) {
    auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
    auto fill = background;
    if (down) fill = fill.brighter(0.13f);
    else if (highlighted) fill = fill.brighter(0.08f);
    const bool primary = button.getComponentID() == "primary";
    if (primary) fill = down ? kAccentDim : kAccent;
    g.setColour(fill);
    g.fillRoundedRectangle(bounds, 8.0f);
    g.setColour(primary ? kAccent : kBorder);
    g.drawRoundedRectangle(bounds, 8.0f, 1.0f);
}

PianoSSMKeyboard::PianoSSMKeyboard(PianoSSMProcessor& processor)
    : processor_(processor) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
    setWantsKeyboardFocus(true);
}

PianoSSMKeyboard::~PianoSSMKeyboard() {
    if (pressedNote_ >= 0) processor_.setVirtualNote(pressedNote_, 0);
}

bool PianoSSMKeyboard::isBlackKey(int note) const noexcept {
    switch (note % 12) {
        case 1: case 3: case 6: case 8: case 10: return true;
        default: return false;
    }
}

int PianoSSMKeyboard::whiteKeyIndex(int note) const noexcept {
    int index = 0;
    for (int n = kFirstNote; n < note; ++n)
        if (!isBlackKey(n)) ++index;
    return index;
}

int PianoSSMKeyboard::noteAt(juce::Point<float> point) const noexcept {
    if (!getLocalBounds().toFloat().contains(point)) return -1;
    const int whiteCount = whiteKeyIndex(kLastNote) + 1;
    const float whiteWidth = getWidth() / static_cast<float>(whiteCount);
    const float blackWidth = whiteWidth * 0.60f;
    const float blackHeight = getHeight() * 0.59f;

    if (point.y <= blackHeight) {
        for (int note = kFirstNote; note <= kLastNote; ++note) {
            if (!isBlackKey(note)) continue;
            const float center = (static_cast<float>(whiteKeyIndex(note - 1)) + 1.0f) * whiteWidth;
            const juce::Rectangle<float> key(center - blackWidth * 0.5f, 0.0f,
                                               blackWidth, blackHeight);
            if (key.contains(point)) return note;
        }
    }

    for (int note = kFirstNote; note <= kLastNote; ++note) {
        if (isBlackKey(note)) continue;
        const float x = static_cast<float>(whiteKeyIndex(note)) * whiteWidth;
        if (point.x >= x && point.x < x + whiteWidth) return note;
    }
    return -1;
}

void PianoSSMKeyboard::setPressedNote(int note) {
    if (note == pressedNote_) return;
    if (pressedNote_ >= 0) processor_.setVirtualNote(pressedNote_, 0);
    pressedNote_ = note;
    if (pressedNote_ >= 0) processor_.setVirtualNote(pressedNote_, 100);
    repaint();
}

void PianoSSMKeyboard::paint(juce::Graphics& g) {
    const int whiteCount = whiteKeyIndex(kLastNote) + 1;
    const float whiteWidth = getWidth() / static_cast<float>(whiteCount);
    const float blackWidth = whiteWidth * 0.60f;
    const float blackHeight = getHeight() * 0.59f;

    g.fillAll(kPanel);
    for (int note = kFirstNote; note <= kLastNote; ++note) {
        if (isBlackKey(note)) continue;
        const float x = static_cast<float>(whiteKeyIndex(note)) * whiteWidth;
        const bool pressed = note == pressedNote_;
        auto key = juce::Rectangle<float>(x + 0.5f, 0.5f, whiteWidth - 1.0f,
                                          static_cast<float>(getHeight()) - 1.0f);
        juce::ColourGradient gradient(pressed ? juce::Colour(0xffb9fff0) : juce::Colour(0xfff4f7f8),
                                      0.0f, 0.0f,
                                      pressed ? juce::Colour(0xff5fc9b7) : juce::Colour(0xffc6d0d7),
                                      0.0f, static_cast<float>(getHeight()), false);
        g.setGradientFill(gradient);
        g.fillRoundedRectangle(key, 3.0f);
        g.setColour(juce::Colour(0xff738492));
        g.drawRoundedRectangle(key, 3.0f, 0.8f);
        if (note % 12 == 0 && whiteWidth >= 10.0f) {
            g.setColour(pressed ? juce::Colour(0xff103b38) : juce::Colour(0xff627583));
            g.setFont(juce::Font(juce::jlimit(8.0f, 10.0f, whiteWidth * 0.55f),
                                 juce::Font::bold));
            g.drawText(midiNoteName(note), key.toNearestInt().withTrimmedTop(getHeight() - 18)
                       .withHeight(14), juce::Justification::centred, false);
        }
    }

    for (int note = kFirstNote; note <= kLastNote; ++note) {
        if (!isBlackKey(note)) continue;
        const float center = (static_cast<float>(whiteKeyIndex(note - 1)) + 1.0f) * whiteWidth;
        const juce::Rectangle<float> key(center - blackWidth * 0.5f, 0.0f,
                                          blackWidth, blackHeight);
        const bool pressed = note == pressedNote_;
        juce::ColourGradient gradient(pressed ? juce::Colour(0xff57c7b6) : juce::Colour(0xff344958),
                                      key.getX(), 0.0f,
                                      pressed ? juce::Colour(0xff236d67) : juce::Colour(0xff0b141d),
                                      key.getX(), blackHeight, false);
        g.setGradientFill(gradient);
        g.fillRoundedRectangle(key, 3.0f);
        g.setColour(juce::Colour(0xff03070b));
        g.drawRoundedRectangle(key, 3.0f, 1.0f);
    }
}

void PianoSSMKeyboard::mouseDown(const juce::MouseEvent& event) {
    if (event.mods.isLeftButtonDown())
        setPressedNote(noteAt(event.position));
}

void PianoSSMKeyboard::mouseDrag(const juce::MouseEvent& event) {
    if (event.mods.isLeftButtonDown())
        setPressedNote(noteAt(event.position));
}

void PianoSSMKeyboard::mouseUp(const juce::MouseEvent&) {
    setPressedNote(-1);
}

void PianoSSMStatusPanel::setLines(const juce::String& a, const juce::String& b,
                                    const juce::String& c, const juce::String& d) {
    lines_ = {{a, b, c, d}};
    repaint();
}

void PianoSSMStatusPanel::paint(juce::Graphics& g) {
    auto bounds = getLocalBounds().toFloat();
    g.setColour(juce::Colour(0xff0b141e));
    g.fillRoundedRectangle(bounds, 10.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(bounds.reduced(0.5f), 10.0f, 1.0f);
    g.setFont(juce::Font("Consolas", 10.5f, juce::Font::plain));
    for (size_t i = 0; i < lines_.size(); ++i) {
        const float y = 6.0f + static_cast<float>(i) * 15.0f;
        g.setColour(i == 0 ? kAccent : (i == 1 ? kText : kMuted));
        g.drawText(lines_[i], 12, static_cast<int>(y), getWidth() - 24, 17,
                   juce::Justification::centredLeft, true);
    }
}

PianoSSMEditor::PianoSSMEditor(PianoSSMProcessor& processor)
    : AudioProcessorEditor(&processor), processor_(processor), keyboard_(processor) {
    // Set this before the initial setSize(), because JUCE calls resized() while
    // establishing the editor bounds. Otherwise the Standalone-only button can
    // be created later with no bounds until the user manually resizes the window.
    // The holder exists in the Standalone app and is absent in a VST3 host.
    standaloneMode_ = juce::StandalonePluginHolder::getInstance() != nullptr;
    setSize(1000, 700);
    setResizable(true, true);
    setResizeLimits(900, 650, 1400, 1000);
    setLookAndFeel(&lookAndFeel_);
    diagnosticRootDirectory_ = getDiagnosticRootDirectory();

    styleLabel(titleLabel_, "PIANO-SSM", 25.0f, kText, true);
    styleLabel(subtitleLabel_, "MODEL-BASED INSTRUMENT  /  MIDI WORKSTATION", 10.5f, kMuted, true);
    styleLabel(bankLabel_, "No model bank loaded", 12.0f, kText);
    styleLabel(sizeLabel_, "MODEL SIZE", 10.0f, kMuted, true);
    styleLabel(rateLabel_, "ENGINE RATE", 10.0f, kMuted, true);
    styleLabel(yearLabel_, "MODEL HEAD", 10.0f, kMuted, true);
    styleLabel(channelLabel_, "MIDI INPUT", 10.0f, kMuted, true);
    styleLabel(volumeLabel_, "MASTER OUTPUT", 10.0f, kMuted, true);
    styleLabel(gainValueLabel_, "0.0 dB", 17.0f, kAccent, true);
    styleLabel(statusLabel_, "READY  /  Select a model and play", 11.0f, kAccent, true);

    addAndMakeVisible(titleLabel_);
    addAndMakeVisible(subtitleLabel_);
    addAndMakeVisible(bankLabel_);
    addAndMakeVisible(sizeLabel_);
    addAndMakeVisible(rateLabel_);
    addAndMakeVisible(yearLabel_);
    addAndMakeVisible(channelLabel_);
    addAndMakeVisible(volumeLabel_);
    addAndMakeVisible(gainValueLabel_);
    addAndMakeVisible(statusLabel_);

    sizeBox_.addItem("S   /   LIGHT", static_cast<int>(pssm::ModelSize::S));
    sizeBox_.addItem("L   /   BALANCED", static_cast<int>(pssm::ModelSize::L));
    sizeBox_.addItem("XL  /   HIGH CAPACITY", static_cast<int>(pssm::ModelSize::XL));
    sizeBox_.setSelectedId(static_cast<int>(processor_.getSelectedSize()), juce::dontSendNotification);
    addAndMakeVisible(sizeBox_);

    rateBox_.addItem("16 kHz", 16000);
    rateBox_.addItem("24 kHz", 24000);
    rateBox_.addItem("44.1 kHz", 44100);
    rateBox_.setSelectedId(processor_.getSelectedSampleRate(), juce::dontSendNotification);
    addAndMakeVisible(rateBox_);

    for (int year : {2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018})
        yearBox_.addItem(juce::String(year), year);
    yearBox_.setSelectedId(static_cast<int>(processor_.getSelectedYear()), juce::dontSendNotification);
    addAndMakeVisible(yearBox_);

    channelBox_.addItem("OMNI  /  ALL CHANNELS", 1);
    for (int channel = 1; channel <= 16; ++channel)
        channelBox_.addItem("CHANNEL " + juce::String(channel), channel + 1);
    channelBox_.setSelectedId(processor_.getMidiChannelFilter() + 1, juce::dontSendNotification);
    addAndMakeVisible(channelBox_);

    volumeSlider_.setSliderStyle(juce::Slider::LinearHorizontal);
    volumeSlider_.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    volumeSlider_.setRange(-60.0, 0.0, 0.1);
    volumeSlider_.setValue(juce::Decibels::gainToDecibels(processor_.getMasterGain(), -60.0f),
                           juce::dontSendNotification);
    volumeSlider_.setDoubleClickReturnValue(true, 0.0);
    volumeSlider_.setScrollWheelEnabled(true);
    volumeSlider_.onValueChange = [this] { updateGain(); };
    addAndMakeVisible(volumeSlider_);

    browseButton_.setComponentID("secondary");
    applyButton_.setComponentID("primary");
    midiResetButton_.setComponentID("secondary");
    addAndMakeVisible(browseButton_);
    addAndMakeVisible(applyButton_);
    addAndMakeVisible(midiResetButton_);
    if (standaloneMode_) {
        diagnosticsButton_.setComponentID("secondary");
        diagnosticsButton_.setTooltip("Run a built-in 10-second test or a 60-second test using a selected MIDI file.");
        addAndMakeVisible(diagnosticsButton_);
        diagnosticsButton_.onClick = [this] { showDiagnosticsMenu(); };
    }
    addAndMakeVisible(statusPanel_);
    addAndMakeVisible(keyboard_);

    browseButton_.onClick = [this] { browseForBank(); };
    applyButton_.onClick = [this] { applySelection(); };
    midiResetButton_.onClick = [this] {
        processor_.requestMidiReset();
        statusLabel_.setText("MIDI STATE CLEARED  /  RELEASE AND RETRIGGER HELD KEYS",
                             juce::dontSendNotification);
    };
    channelBox_.onChange = [this] {
        processor_.setMidiChannelFilter(channelBox_.getSelectedId() - 1);
        statusLabel_.setText(channelBox_.getSelectedId() == 1
            ? "MIDI INPUT  /  OMNI CHANNEL MODE"
            : "MIDI INPUT  /  FILTERED TO CHANNEL " +
              juce::String(channelBox_.getSelectedId() - 1), juce::dontSendNotification);
    };

    refreshChoices();
    updateGain();
    refreshTelemetry();
    startTimerHz(15);
}

PianoSSMEditor::~PianoSSMEditor() {
    if (processor_.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::running)
        processor_.cancelDiagnosticTest();
    setLookAndFeel(nullptr);
}

void PianoSSMEditor::paint(juce::Graphics& g) {
    g.fillAll(kBackground);
    juce::ColourGradient background(juce::Colour(0xff142433), 0.0f, 0.0f,
                                     kBackground, 0.0f, static_cast<float>(getHeight()), false);
    g.setGradientFill(background);
    g.fillRect(getLocalBounds());

    auto area = getLocalBounds().reduced(22).toFloat();
    auto header = area.removeFromTop(64.0f);
    g.setColour(kAccent);
    g.fillRoundedRectangle(juce::Rectangle<float>(header.getX(), header.getY() + 8.0f,
                                                   4.0f, 38.0f), 2.0f);
    g.setColour(kMuted);
    g.setFont(10.0f);
    g.drawText("01  /  INSTRUMENT BANK", 26, 87, getWidth() - 52, 14,
               juce::Justification::centredLeft);

    auto bank = area.removeFromTop(76.0f);
    g.setColour(kPanel);
    g.fillRoundedRectangle(bank, 12.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(bank, 12.0f, 1.0f);
    area.removeFromTop(14.0f);

    auto controls = area.removeFromTop(188.0f);
    const float leftWidth = controls.getWidth() * 0.61f;
    auto modelPanel = controls.removeFromLeft(leftWidth);
    g.setColour(kPanel);
    g.fillRoundedRectangle(modelPanel, 12.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(modelPanel, 12.0f, 1.0f);
    controls.removeFromLeft(14.0f);
    g.setColour(kPanel);
    g.fillRoundedRectangle(controls, 12.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(controls, 12.0f, 1.0f);
    area.removeFromTop(14.0f);

    auto performance = area;
    g.setColour(kPanel);
    g.fillRoundedRectangle(performance, 12.0f);
    g.setColour(kBorder);
    g.drawRoundedRectangle(performance, 12.0f, 1.0f);
    g.setColour(kMuted);
    g.setFont(10.0f);
    g.drawText("04  /  88-KEY PERFORMANCE INPUT", performance.getX() + 16.0f,
               performance.getY() + 10.0f, 300.0f, 16.0f,
               juce::Justification::centredLeft);
    g.setColour(kAccentDim);
    g.drawText("A0  -  C8     /     CLICK OR DRAG TO PLAY", performance.getRight() - 330.0f,
               performance.getY() + 10.0f, 314.0f, 16.0f,
               juce::Justification::centredRight);
}

void PianoSSMEditor::resized() {
    auto area = getLocalBounds().reduced(22);
    auto header = area.removeFromTop(64);
    const auto headerBounds = header;
    titleLabel_.setBounds(header.removeFromTop(34).withWidth(300));
    subtitleLabel_.setBounds(header.removeFromTop(18).withHeight(18));
    if (standaloneMode_)
        diagnosticsButton_.setBounds(headerBounds.getRight() - 154,
                                     headerBounds.getY() + 12, 154, 34);

    area.removeFromTop(14);
    auto bank = area.removeFromTop(76).reduced(16, 12);
    browseButton_.setBounds(bank.removeFromRight(128).withHeight(36).withY(bank.getY() + 8));
    bank.removeFromRight(12);
    bankLabel_.setBounds(bank.withY(bank.getY() + 8).withHeight(36));

    area.removeFromTop(14);
    auto controls = area.removeFromTop(188);
    const int leftWidth = static_cast<int>(controls.getWidth() * 0.61f);
    auto modelPanel = controls.removeFromLeft(leftWidth).reduced(16, 12);
    controls.removeFromLeft(14);
    auto outputPanel = controls.reduced(16, 12);

    auto modelFields = modelPanel.removeFromTop(68);
    auto field = [](juce::Rectangle<int> r, juce::Label& label, juce::ComboBox& box) {
        label.setBounds(r.removeFromTop(17));
        r.removeFromTop(5);
        box.setBounds(r.removeFromTop(32));
    };
    const int gap = 12;
    const int col = (modelFields.getWidth() - gap * 2) / 3;
    auto a = modelFields.removeFromLeft(col);
    modelFields.removeFromLeft(gap);
    auto b = modelFields.removeFromLeft(col);
    modelFields.removeFromLeft(gap);
    auto c = modelFields;
    field(a, sizeLabel_, sizeBox_);
    field(b, rateLabel_, rateBox_);
    field(c, yearLabel_, yearBox_);

    auto modelBottom = modelPanel.removeFromBottom(56);
    field(juce::Rectangle<int>(modelBottom.getX(), modelBottom.getY(), modelBottom.getWidth() / 2,
                               modelBottom.getHeight()), channelLabel_, channelBox_);
    applyButton_.setBounds(modelBottom.removeFromRight(146).withHeight(34).withY(modelBottom.getY() + 4));

    auto outputTop = outputPanel.removeFromTop(20);
    volumeLabel_.setBounds(outputTop.removeFromLeft(outputTop.getWidth() - 105));
    gainValueLabel_.setBounds(outputTop);
    outputPanel.removeFromTop(4);
    volumeSlider_.setBounds(outputPanel.removeFromTop(22));
    outputPanel.removeFromTop(5);
    auto outputBottom = outputPanel.removeFromTop(30);
    midiResetButton_.setBounds(outputBottom.removeFromLeft(118).withHeight(34));
    outputBottom.removeFromLeft(10);
    statusLabel_.setBounds(outputBottom);
    outputPanel.removeFromTop(5);
    statusPanel_.setBounds(outputPanel.removeFromTop(70));

    area.removeFromTop(14);
    auto performance = area.reduced(14, 30);
    keyboard_.setBounds(performance);
}

void PianoSSMEditor::browseForBank() {
    chooser_ = std::make_unique<juce::FileChooser>(
        "Select the combined Piano-SSM model bank",
        juce::File::getSpecialLocation(juce::File::userHomeDirectory), "*.pssmb");

    juce::Component::SafePointer<PianoSSMEditor> safeThis(this);
    chooser_->launchAsync(
        juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
        [safeThis](const juce::FileChooser& chooser) {
            if (safeThis == nullptr) return;
            const auto selectedFile = chooser.getResult();
            if (selectedFile == juce::File()) return;
            juce::String error;
            if (safeThis->processor_.loadModelBank(selectedFile, error)) {
                safeThis->statusLabel_.setText("MODEL BANK LOADED  /  " +
                    juce::String(safeThis->processor_.getModelChoices().size()) + " ENTRIES",
                    juce::dontSendNotification);
                safeThis->refreshChoices();
            } else {
                safeThis->statusLabel_.setText("LOAD FAILED  /  " + error, juce::dontSendNotification);
            }
            safeThis->refreshTelemetry();
        });
}

juce::File PianoSSMEditor::getDiagnosticRootDirectory() const {
    return standaloneExecutableFolder().getChildFile("PianoSSM_Diagnostics");
}

void PianoSSMEditor::showDiagnosticsMenu() {
    if (!standaloneMode_)
        return;

    const bool running =
        processor_.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::running;
    juce::PopupMenu menu;
    menu.addItem(1, "Run built-in 10-second audio diagnostic", !running && processor_.isModelReady());
    menu.addItem(5, "Run 60-second diagnostic using a MIDI file...", !running && processor_.isModelReady());
    menu.addItem(2, "Open diagnostic folder");
    menu.addItem(4, "Audio device / driver settings (WASAPI test)", !running);
    if (running)
        menu.addItem(3, "Cancel diagnostic test");

    juce::Component::SafePointer<PianoSSMEditor> safeThis(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&diagnosticsButton_),
        [safeThis](int result) {
            if (safeThis == nullptr)
                return;
            if (result == 1) {
                safeThis->startDiagnosticTest();
            } else if (result == 2) {
                auto folder = safeThis->getDiagnosticRootDirectory();
                if (folder.createDirectory().failed()) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Diagnostics",
                        "Cannot create the diagnostic folder next to Piano-SSM.exe.\n"
                        "Move the application to a writable folder and try again.");
                    return;
                }
                folder.revealToUser();
            } else if (result == 3) {
                safeThis->processor_.cancelDiagnosticTest();
                safeThis->diagnosticsButton_.setButtonText("DIAGNOSTICS");
                safeThis->statusLabel_.setText("DIAGNOSTIC TEST CANCELLED",
                                               juce::dontSendNotification);
            } else if (result == 4) {
                safeThis->showAudioDeviceSettings();
            } else if (result == 5) {
                safeThis->chooseMidiDiagnosticFile();
            }
        });
}

void PianoSSMEditor::chooseMidiDiagnosticFile() {
    if (!standaloneMode_ ||
        processor_.getDiagnosticStatus() == PianoSSMProcessor::DiagnosticStatus::running)
        return;

    midiChooser_ = std::make_unique<juce::FileChooser>(
        "Select a Standard MIDI file for the 60-second diagnostic",
        juce::File{}, "*.mid;*.midi");
    juce::Component::SafePointer<PianoSSMEditor> safeThis(this);
    midiChooser_->launchAsync(
        juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
        [safeThis](const juce::FileChooser& chooser) {
            if (safeThis == nullptr)
                return;
            const auto file = chooser.getResult();
            if (file.existsAsFile())
                safeThis->startMidiDiagnosticTest(file);
        });
}

void PianoSSMEditor::showAudioDeviceSettings() {
    if (!standaloneMode_)
        return;

    auto* holder = juce::StandalonePluginHolder::getInstance();
    if (holder == nullptr)
        return;

    auto selector = std::make_unique<juce::AudioDeviceSelectorComponent>(
        holder->deviceManager,
        0, 0,       // no audio inputs
        2, 2,       // stereo output
        false, false, true, false);
    selector->setSize(560, 420);

    juce::DialogWindow::LaunchOptions options;
    options.content.setOwned(selector.release());
    options.dialogTitle = "Piano-SSM Audio Device Settings";
    options.dialogBackgroundColour = kPanel;
    options.escapeKeyTriggersCloseButton = true;
    options.useNativeTitleBar = true;
    options.resizable = true;
    options.launchAsync();

    statusLabel_.setText(
        "AUDIO SETUP  /  Compare Windows Audio (WASAPI) with DirectSound.",
        juce::dontSendNotification);
}

void PianoSSMEditor::setDiagnosticUiLocked(bool locked) {
    const bool enabled = !locked;
    browseButton_.setEnabled(enabled);
    sizeBox_.setEnabled(enabled);
    rateBox_.setEnabled(enabled);
    yearBox_.setEnabled(enabled);
    channelBox_.setEnabled(enabled);
    volumeSlider_.setEnabled(enabled);
    applyButton_.setEnabled(enabled);
    midiResetButton_.setEnabled(enabled);
    keyboard_.setEnabled(enabled);
}

void PianoSSMEditor::startMidiDiagnosticTest(const juce::File& file) {
    if (!standaloneMode_)
        return;
    diagnosticRootDirectory_ = getDiagnosticRootDirectory();
    if (diagnosticRootDirectory_.createDirectory().failed()) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon, "Diagnostics",
            "Cannot create PianoSSM_Diagnostics beside Piano-SSM.exe.\n"
            "Please run the application from a folder where you can write files.");
        return;
    }

    juce::String error;
    if (!processor_.startMidiFileDiagnosticTest(file, error, 60)) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon, "MIDI diagnostics", error);
        return;
    }

    diagnosticExportHandled_ = false;
    setDiagnosticUiLocked(true);
    diagnosticsButton_.setButtonText("MIDI 0%");
    statusLabel_.setText("MIDI DIAGNOSTIC  /  " + file.getFileName() +
                         "  /  60 SECONDS PLAY + 2 SECONDS RELEASE",
                         juce::dontSendNotification);
}

void PianoSSMEditor::startDiagnosticTest() {
    if (!standaloneMode_)
        return;
    diagnosticRootDirectory_ = getDiagnosticRootDirectory();
    if (diagnosticRootDirectory_.createDirectory().failed()) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon, "Diagnostics",
            "Cannot create PianoSSM_Diagnostics beside Piano-SSM.exe.\n"
            "Please run the application from a folder where you can write files.");
        return;
    }

    juce::String error;
    if (!processor_.startDiagnosticTest(error)) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon, "Diagnostics", error);
        return;
    }

    diagnosticExportHandled_ = false;
    setDiagnosticUiLocked(true);
    diagnosticsButton_.setButtonText("TEST 0%");
    statusLabel_.setText("DIAGNOSTIC RUNNING  /  10 SECONDS - DO NOT CHANGE AUDIO SETTINGS",
                         juce::dontSendNotification);
}

void PianoSSMEditor::refreshDiagnosticStatus() {
    if (!standaloneMode_)
        return;

    const auto state = processor_.getDiagnosticStatus();
    if (state == PianoSSMProcessor::DiagnosticStatus::running) {
        diagnosticsButton_.setButtonText(
            (processor_.isMidiFileDiagnosticMode() ? "MIDI " : "TEST ") +
            juce::String(processor_.getDiagnosticProgressPercent()) + "%");
        return;
    }

    if (state == PianoSSMProcessor::DiagnosticStatus::completed && !diagnosticExportHandled_) {
        diagnosticExportHandled_ = true;
        setDiagnosticUiLocked(false);
        const auto stamp = juce::Time::getCurrentTime().formatted("%Y%m%d_%H%M%S");
        lastDiagnosticRunDirectory_ = diagnosticRootDirectory_.getChildFile("Run_" + stamp);
        juce::String error;
        if (processor_.saveDiagnosticPackage(lastDiagnosticRunDirectory_, error)) {
            diagnosticsButton_.setButtonText("DIAGNOSTICS");
            statusLabel_.setText("DIAGNOSTIC SAVED  /  " +
                lastDiagnosticRunDirectory_.getFileName() + " - ZIP THIS FOLDER TO SHARE",
                juce::dontSendNotification);
            lastDiagnosticRunDirectory_.revealToUser();
        } else {
            diagnosticsButton_.setButtonText("DIAGNOSTICS");
            statusLabel_.setText("DIAGNOSTIC EXPORT FAILED  /  " + error,
                                 juce::dontSendNotification);
            juce::AlertWindow::showMessageBoxAsync(
                juce::AlertWindow::WarningIcon, "Diagnostics export failed", error);
        }
        return;
    }

    if (state == PianoSSMProcessor::DiagnosticStatus::cancelled) {
        setDiagnosticUiLocked(false);
        diagnosticsButton_.setButtonText("DIAGNOSTICS");
        return;
    }

    if (state == PianoSSMProcessor::DiagnosticStatus::failed) {
        setDiagnosticUiLocked(false);
        diagnosticsButton_.setButtonText("DIAGNOSTICS");
        statusLabel_.setText("DIAGNOSTIC TEST FAILED", juce::dontSendNotification);
    }
}

void PianoSSMEditor::refreshChoices() {
    const auto path = processor_.getBankPath();
    bankLabel_.setText(path.isNotEmpty() ? juce::File(path).getFileName() : "No model bank loaded",
                       juce::dontSendNotification);
    const bool hasChoices = !processor_.getModelChoices().empty();
    yearBox_.setEnabled(hasChoices);
    applyButton_.setEnabled(hasChoices);
}

void PianoSSMEditor::applySelection() {
    const auto size = static_cast<pssm::ModelSize>(sizeBox_.getSelectedId());
    const int rate = rateBox_.getSelectedId();
    const uint32_t year = static_cast<uint32_t>(yearBox_.getSelectedId());
    juce::String error;
    if (processor_.selectModel(size, rate, year, error))
        statusLabel_.setText("ACTIVE  /  " + juce::String(pssm::modelSizeName(size)) + "  /  " +
                             rateName(rate) + "  /  " + juce::String(year), juce::dontSendNotification);
    else
        statusLabel_.setText("MODEL SWITCH FAILED  /  " + error, juce::dontSendNotification);
    refreshTelemetry();
}

void PianoSSMEditor::updateGain() {
    const float db = static_cast<float>(volumeSlider_.getValue());
    processor_.setMasterGain(juce::Decibels::decibelsToGain(db, -60.0f));
    gainValueLabel_.setText(db <= -59.9f ? "-INF dB" : juce::String(db, 1) + " dB",
                            juce::dontSendNotification);
}

void PianoSSMEditor::timerCallback() {
    refreshDiagnosticStatus();
    refreshTelemetry();
}

void PianoSSMEditor::refreshTelemetry() {
    const bool ready = processor_.isModelReady();
    const int hostRate = processor_.getHostSampleRate();
    const int engineRate = processor_.getSelectedSampleRate();
    const int filter = processor_.getMidiChannelFilter();
    const uint32_t packed = processor_.getLastMidiEvent();
    juce::String midiLine = "MIDI  --    KEYS " +
                            juce::String(processor_.getActiveNoteCount()).paddedLeft('0', 2);
    if (packed != 0) {
        const int status = static_cast<int>((packed >> 16) & 0xffu);
        const int data1 = static_cast<int>((packed >> 8) & 0xffu);
        const int data2 = static_cast<int>(packed & 0xffu);
        const int type = status & 0xf0;
        const int channel = (status & 0x0f) + 1;
        if (type == 0x90 && data2 > 0)
            midiLine = "CH" + juce::String(channel) + "  " + midiNoteName(data1) + "  ON " + juce::String(data2);
        else if (type == 0x80 || (type == 0x90 && data2 == 0))
            midiLine = "CH" + juce::String(channel) + "  " + midiNoteName(data1) + "  OFF";
        else if (type == 0xb0)
            midiLine = "CH" + juce::String(channel) + "  CC" + juce::String(data1) + " = " + juce::String(data2);
        else if (type == 0xe0)
            midiLine = "CH" + juce::String(channel) + "  PITCH BEND " +
                       juce::String(data1 | (data2 << 7));
        else if (type == 0xd0)
            midiLine = "CH" + juce::String(channel) + "  CHANNEL PRESSURE " + juce::String(data1);
        else if (type == 0xa0)
            midiLine = "CH" + juce::String(channel) + "  POLY PRESSURE " +
                       midiNoteName(data1) + " " + juce::String(data2);
        else if (type == 0xc0)
            midiLine = "CH" + juce::String(channel) + "  PROGRAM " + juce::String(data1 + 1);
    }

    const float peak = processor_.getOutputPeak();
    const float peakDb = peak > 1.0e-6f ? 20.0f * std::log10(peak) : -90.0f;
    const auto loadText = juce::String(processor_.getRealtimeLoadPercent(), 1);
    const auto latency = processor_.getLatencySamples();
    const float autoGainDb = juce::Decibels::gainToDecibels(
        processor_.getAutoGainLinear(), -60.0f);
    const auto late = processor_.getRealtimeLateCount();
    const auto resamplerResets = processor_.getResamplerResetCount();
    const auto dropped = processor_.getDroppedMidiEventCount();

    statusPanel_.setLines(
        "ENGINE  " + juce::String(ready ? "READY" : "NO BANK") +
            "   HOST " + rateName(hostRate) + "   MODEL " + rateName(engineRate),
        midiLine + "   ACTIVE " + juce::String(processor_.getActiveNoteCount()),
        "OUT " + juce::String(peakDb, 1) + " dB   LOAD " + loadText +
            "%   LAT " + juce::String(latency) + "   AUTO " +
            (autoGainDb >= 0.0f ? "+" : "") + juce::String(autoGainDb, 1) + " dB",
        "MIDI " + juce::String(filter == 0 ? "OMNI" : "CH " + juce::String(filter)) +
            "   EVENTS " + juce::String(static_cast<int64_t>(processor_.getMidiEventCount())) +
            "   LATE " + juce::String(static_cast<int64_t>(late)) +
            "   RS " + juce::String(static_cast<int64_t>(resamplerResets)) +
            "   DROP " + juce::String(static_cast<int64_t>(dropped)));
}
