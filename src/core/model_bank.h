#pragma once

#include "ssm_model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pssm {

enum class ModelSize : char { S = 'S', L = 'L', XL = 'X' };

const char* modelSizeName(ModelSize size);

struct ModelChoice {
    std::string id;               // Stable selection ID, for example "XL_44100"
    ModelSize size = ModelSize::S;
    int sampleRate = 0;
    int stateSize = 0;
    int headCount = 0;
    uint32_t years[kMaxHeads] = {};

    int headIndexForYear(uint32_t year) const;
};

// Reads the single-file .pssmb bank created by tools/pack_model_bank.py.
// Metadata is read at open(); only the selected model's weights are read by load().
// Call open()/load() before starting the audio thread. Never call them from process().
class ModelBank {
public:
    bool open(const std::string& path, std::string& err);
    void close();

    size_t count() const { return entries_.size(); }
    const ModelChoice* choice(size_t index) const;
    int find(ModelSize size, int sampleRate) const;

    bool load(size_t index, Model& out, std::string& err) const;
    bool load(ModelSize size, int sampleRate, Model& out, std::string& err) const;

    const std::string& path() const { return path_; }

private:
    struct Entry {
        ModelChoice choice;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t crc32 = 0;
    };

    std::string path_;
    uint64_t fileBytes_ = 0;
    std::vector<Entry> entries_;
};

}  // namespace pssm
