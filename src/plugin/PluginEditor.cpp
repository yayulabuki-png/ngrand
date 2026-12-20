#include "PluginEditor.h"

#include <array>

PianoSSMKeyboard::PianoSSMKeyboard(PianoSSMProcessor& processor)
    : processor_(processor) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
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
    const int whiteCount = whiteKeyIndex(kLastNote) + 1;
    const float whiteWidth = getWidth() / static_cast<float>(whiteCount);
    const float blackWidth = whiteWidth * 0.62f;
    const float blackHeight = getHeight() * 0.61f;

    if (point.y <= blackHeight) {
        for (int note = kFirstNote; note <= kLastNote; ++note) {
            if (!isBlackKey(note)) continue;
            const float center = (static_cast<float>(whiteKeyIndex(note - 1)) + 1.0f) * whiteWidth;
            const juce::Rectangle<float> key(center - blackWidth * 0.5f, 0.0f, blackWidth, blackHeight);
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
    const float blackWidth = whiteWidth * 0.62f;
    const float blackHeight = getHeight() * 0.61f;

    g.fillAll(juce::Colour(0xff111820));
    for (int note = kFirstNote; note <= kLastNote; ++note) {
        if (isBlackKey(note)) continue;
        const float x = static_cast<float>(whiteKeyIndex(note)) * whiteWidth;
        const bool pressed = note == pressedNote_;
        g.setColour(pressed ? juce::Colour(0xff83c5be) : juce::Colour(0xffe9edf0));
        g.fillRect(juce::Rectangle<float>(x, 0.0f, whiteWidth, getHeight()));
        g.setColour(juce::Colour(0xff38434d));
        g.drawRect(juce::Rectangle<float>(x, 0.0f, whiteWidth, getHeight()), 1.0f);
    }

    for (int note = kFirstNote; note <= kLastNote; ++note) {
        if (!isBlackKey(note)) continue;
        const float center = (static_cast<float>(whiteKeyIndex(note - 1)) + 1.0f) * whiteWidth;
        const juce::Rectangle<float> key(center - blackWidth * 0.5f, 0.0f, blackWidth, blackHeight);
        g.setColour(note == pressedNote_ ? juce::Colour(0xff287a78) : juce::Colour(0xff17212a));
        g.fillRoundedRectangle(key, 2.5f);
        g.setColour(juce::Colour(0xff06090d));
        g.drawRoundedRectangle(key, 2.5f, 1.0f);
    }
}

void PianoSSMKeyboard::mouseDown(const juce::MouseEvent& event) {
    setPressedNote(noteAt(event.position));
}

void PianoSSMKeyboard::mouseDrag(const juce::MouseEvent& event) {
    setPressedNote(noteAt(event.position));
}

void PianoSSMKeyboard::mouseUp(const juce::MouseEvent&) {
    setPressedNote(-1);
}

PianoSSMEditor::PianoSSMEditor(PianoSSMProcessor& processor)
    : AudioProcessorEditor(&processor), processor_(processor), keyboard_(processor) {
    setSize(720, 430);
    setResizable(true, true);
    setResizeLimits(600, 390, 1000, 620);

    titleLabel_.setText("PIANO-SSM", juce::dontSendNotification);
    titleLabel_.setFont(juce::Font(26.0f, juce::Font::bold));
    titleLabel_.setColour(juce::Label::textColourId, juce::Colour(0xffeef4f6));
    addAndMakeVisible(titleLabel_);

    bankLabel_.setText("No model bank loaded", juce::dontSendNotification);
    bankLabel_.setColour(juce::Label::textColourId, juce::Colour(0xffa9b7c0));
    addAndMakeVisible(bankLabel_);

    const auto configureLabel = [this](juce::Label& label, const juce::String& text) {
        label.setText(text, juce::dontSendNotification);
        label.setColour(juce::Label::textColourId, juce::Colour(0xffb9c7cf));
        label.setJustificationType(juce::Justification::centredLeft);
        addAndMakeVisible(label);
    };
    configureLabel(sizeLabel_, "Model size");
    configureLabel(rateLabel_, "Engine rate");
    configureLabel(yearLabel_, "Year head");

    sizeBox_.addItem("S  /  Light CPU", static_cast<int>(pssm::ModelSize::S));
    sizeBox_.addItem("L  /  Balanced", static_cast<int>(pssm::ModelSize::L));
    sizeBox_.addItem("XL  /  Highest capacity", static_cast<int>(pssm::ModelSize::XL));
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

    addAndMakeVisible(browseButton_);
    addAndMakeVisible(applyButton_);
    addAndMakeVisible(keyboard_);

    statusLabel_.setColour(juce::Label::textColourId, juce::Colour(0xff83c5be));
    statusLabel_.setJustificationType(juce::Justification::centredLeft);
    statusLabel_.setText(processor_.isModelReady() ? "Model ready - MIDI input enabled" :
                                                    "Load a model bank to begin", juce::dontSendNotification);
    addAndMakeVisible(statusLabel_);

    browseButton_.onClick = [this] { browseForBank(); };
    applyButton_.onClick = [this] { applySelection(); };
    refreshChoices();
}

void PianoSSMEditor::paint(juce::Graphics& g) {
    g.fillAll(juce::Colour(0xff18232d));
    g.setColour(juce::Colour(0xff263642));
    g.drawRoundedRectangle(getLocalBounds().toFloat().reduced(8.0f), 12.0f, 1.0f);
    g.setColour(juce::Colour(0xff83c5be));
    g.fillRoundedRectangle(juce::Rectangle<float>(18.0f, 20.0f, 4.0f, 34.0f), 2.0f);
    g.setColour(juce::Colour(0xffa9b7c0));
    g.setFont(12.0f);
    g.drawText("SELECT A MODEL • PLAY WITH MIDI OR THE ON-SCREEN KEYBOARD",
               20, 60, getWidth() - 40, 20, juce::Justification::centredLeft);
}

void PianoSSMEditor::resized() {
    auto area = getLocalBounds().reduced(20);
    titleLabel_.setBounds(area.removeFromTop(36));
    area.removeFromTop(8);
    auto bankRow = area.removeFromTop(34);
    browseButton_.setBounds(bankRow.removeFromRight(145));
    bankRow.removeFromRight(10);
    bankLabel_.setBounds(bankRow);
    area.removeFromTop(16);

    auto controls = area.removeFromTop(58);
    auto field = [&](juce::Label& label, juce::ComboBox& combo, int width) {
        auto column = controls.removeFromLeft(width);
        label.setBounds(column.removeFromTop(18));
        column.removeFromTop(4);
        combo.setBounds(column.removeFromTop(30).reduced(0, 1));
        controls.removeFromLeft(14);
    };
    field(sizeLabel_, sizeBox_, 205);
    field(rateLabel_, rateBox_, 130);
    field(yearLabel_, yearBox_, 115);
    applyButton_.setBounds(controls.removeFromLeft(145).withY(22).withHeight(32));

    area.removeFromTop(8);
    statusLabel_.setBounds(area.removeFromTop(24));
    area.removeFromTop(8);
    keyboard_.setBounds(area.removeFromTop(juce::jmax(120, area.getHeight())));
}

void PianoSSMEditor::browseForBank() {
    chooser_ = std::make_unique<juce::FileChooser>(
        "Select the combined Piano-SSM model bank",
        juce::File::getSpecialLocation(juce::File::userHomeDirectory),
        "*.pssmb");

    juce::Component::SafePointer<PianoSSMEditor> safeThis(this);
    chooser_->launchAsync(
        juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
        [safeThis](const juce::FileChooser& chooser) {
            if (safeThis == nullptr) return;
            const auto selectedFile = chooser.getResult();
            if (selectedFile == juce::File()) return;

            juce::String error;
            if (safeThis->processor_.loadModelBank(selectedFile, error)) {
                safeThis->bankLabel_.setText(selectedFile.getFileName(), juce::dontSendNotification);
                safeThis->sizeBox_.setSelectedId(static_cast<int>(safeThis->processor_.getSelectedSize()),
                                                  juce::dontSendNotification);
                safeThis->rateBox_.setSelectedId(safeThis->processor_.getSelectedSampleRate(),
                                                  juce::dontSendNotification);
                safeThis->yearBox_.setSelectedId(static_cast<int>(safeThis->processor_.getSelectedYear()),
                                                  juce::dontSendNotification);
                safeThis->statusLabel_.setText(
                    "Model bank loaded - " + juce::String(safeThis->processor_.getModelChoices().size()) +
                    " models available", juce::dontSendNotification);
            } else {
                safeThis->statusLabel_.setText("Load failed: " + error, juce::dontSendNotification);
            }
            safeThis->refreshChoices();
        });
}

void PianoSSMEditor::refreshChoices() {
    const auto path = processor_.getBankPath();
    bankLabel_.setText(path.isNotEmpty() ? juce::File(path).getFileName() : "No model bank loaded",
                       juce::dontSendNotification);
    yearBox_.setEnabled(processor_.getModelChoices().size() > 0);
    applyButton_.setEnabled(processor_.getModelChoices().size() > 0);
}

void PianoSSMEditor::applySelection() {
    const auto size = static_cast<pssm::ModelSize>(sizeBox_.getSelectedId());
    const int rate = rateBox_.getSelectedId();
    const uint32_t year = static_cast<uint32_t>(yearBox_.getSelectedId());

    juce::String error;
    if (processor_.selectModel(size, rate, year, error))
        statusLabel_.setText("Active: " + juce::String(pssm::modelSizeName(size)) + " / " +
                             juce::String(rate / 1000.0, 1) + " kHz / " + juce::String(year) +
                             "  •  resampled to host rate", juce::dontSendNotification);
    else
        statusLabel_.setText("Selection failed: " + error, juce::dontSendNotification);
}
