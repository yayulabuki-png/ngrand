#include "model_bank.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace pssm {
namespace {

constexpr unsigned char kMagic[8] = {'P', 'S', 'S', 'M', 'B', '0', '0', '1'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderBytes = 32;
constexpr size_t kEntryBytes = 144;
constexpr uint32_t kMaxEntries = 32;

uint32_t readU32(const unsigned char* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

uint64_t readU64(const unsigned char* p) {
    return uint64_t(readU32(p)) | (uint64_t(readU32(p + 4)) << 32);
}

uint32_t crc32(const unsigned char* data, size_t size) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

bool validRate(uint32_t rate) {
    return rate == 16000u || rate == 24000u || rate == 44100u;
}

bool seekFile(std::FILE* f, uint64_t offset) {
    if (offset > static_cast<uint64_t>(std::numeric_limits<long>::max())) return false;
    return std::fseek(f, static_cast<long>(offset), SEEK_SET) == 0;
}

}  // namespace

const char* modelSizeName(ModelSize size) {
    switch (size) {
        case ModelSize::S: return "S";
        case ModelSize::L: return "L";
        case ModelSize::XL: return "XL";
    }
    return "Unknown";
}

int ModelChoice::headIndexForYear(uint32_t year) const {
    for (int i = 0; i < headCount && i < kMaxHeads; ++i)
        if (years[i] == year) return i;
    return -1;
}

bool ModelBank::open(const std::string& path, std::string& err) {
    close();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open model bank: " + path; return false; }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f); err = "cannot seek model bank: " + path; return false;
    }
    const long end = std::ftell(f);
    if (end < static_cast<long>(kHeaderBytes)) {
        std::fclose(f); err = "model bank is too small: " + path; return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(end);
    unsigned char header[kHeaderBytes] = {};
    if (!seekFile(f, 0) || std::fread(header, 1, sizeof(header), f) != sizeof(header)) {
        std::fclose(f); err = "cannot read model bank header: " + path; return false;
    }
    if (std::memcmp(header, kMagic, sizeof(kMagic)) != 0) {
        std::fclose(f); err = "invalid model bank signature: " + path; return false;
    }

    const uint32_t version = readU32(header + 8);
    const uint32_t count = readU32(header + 12);
    const uint64_t tocOffset = readU64(header + 16);
    const uint64_t dataOffset = readU64(header + 24);
    if (version != kVersion || count == 0 || count > kMaxEntries ||
        tocOffset != kHeaderBytes ||
        dataOffset < tocOffset + uint64_t(count) * kEntryBytes ||
        dataOffset > totalBytes) {
        std::fclose(f); err = "unsupported or inconsistent model bank header"; return false;
    }

    std::vector<unsigned char> toc(size_t(count) * kEntryBytes);
    if (!seekFile(f, tocOffset) || std::fread(toc.data(), 1, toc.size(), f) != toc.size()) {
        std::fclose(f); err = "cannot read model bank index"; return false;
    }
    std::fclose(f);

    std::vector<Entry> parsed;
    parsed.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const unsigned char* p = toc.data() + size_t(i) * kEntryBytes;
        const char arch = static_cast<char>(p[0]);
        const uint32_t sr = readU32(p + 4);
        const uint32_t state = readU32(p + 8);
        const uint32_t heads = readU32(p + 12);
        const uint64_t offset = readU64(p + 16);
        const uint64_t bytes = readU64(p + 24);
        const uint32_t checksum = readU32(p + 32);
        const uint32_t nameBytes = readU32(p + 36);
        const uint32_t expectedState = arch == 'S' ? 64u : (arch == 'L' ? 128u : (arch == 'X' ? 256u : 0u));

        if (expectedState == 0 || !validRate(sr) || state != expectedState ||
            heads == 0 || heads > kMaxHeads || nameBytes == 0 || nameBytes > 63 ||
            offset < dataOffset || bytes < 128 || offset > totalBytes ||
            bytes > totalBytes - offset) {
            err = "invalid model bank entry " + std::to_string(i);
            return false;
        }

        Entry e;
        e.choice.size = arch == 'S' ? ModelSize::S : (arch == 'L' ? ModelSize::L : ModelSize::XL);
        e.choice.sampleRate = static_cast<int>(sr);
        e.choice.stateSize = static_cast<int>(state);
        e.choice.headCount = static_cast<int>(heads);
        e.choice.id.assign(reinterpret_cast<const char*>(p + 40), nameBytes);
        for (uint32_t c = 0; c < nameBytes; ++c) {
            const unsigned char ch = p[40 + c];
            const bool safe = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                              (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
            if (!safe) { err = "invalid model ID in bank entry"; return false; }
        }
        const std::string expectedId = std::string(1, arch) + (arch == 'X' ? "L_" : "_") + std::to_string(sr);
        // The XL identifier uses the readable "XL" prefix while the bundle stores X in its compact arch field.
        if (e.choice.id != expectedId) {
            err = "model ID does not match its architecture/sample-rate metadata";
            return false;
        }
        for (int y = 0; y < kMaxHeads; ++y)
            e.choice.years[y] = readU32(p + 104 + size_t(y) * 4);
        e.offset = offset;
        e.bytes = bytes;
        e.crc32 = checksum;
        for (const Entry& previous : parsed) {
            if (previous.choice.id == e.choice.id) {
                err = "duplicate model ID in model bank: " + e.choice.id;
                return false;
            }
            const uint64_t aEnd = previous.offset + previous.bytes;
            const uint64_t bEnd = e.offset + e.bytes;
            if (previous.offset < bEnd && e.offset < aEnd) {
                err = "overlapping model data in model bank";
                return false;
            }
        }
        parsed.push_back(std::move(e));
    }

    path_ = path;
    fileBytes_ = totalBytes;
    entries_ = std::move(parsed);
    err.clear();
    return true;
}

void ModelBank::close() {
    path_.clear();
    fileBytes_ = 0;
    entries_.clear();
}

const ModelChoice* ModelBank::choice(size_t index) const {
    return index < entries_.size() ? &entries_[index].choice : nullptr;
}

int ModelBank::find(ModelSize size, int sampleRate) const {
    for (size_t i = 0; i < entries_.size(); ++i)
        if (entries_[i].choice.size == size && entries_[i].choice.sampleRate == sampleRate)
            return static_cast<int>(i);
    return -1;
}

bool ModelBank::load(size_t index, Model& out, std::string& err) const {
    if (index >= entries_.size()) { err = "model selection index is out of range"; return false; }
    const Entry& entry = entries_[index];
    if (entry.bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        err = "selected model is too large for this process";
        return false;
    }

    std::FILE* f = std::fopen(path_.c_str(), "rb");
    if (!f) { err = "cannot reopen model bank: " + path_; return false; }
    std::vector<unsigned char> bytes(static_cast<size_t>(entry.bytes));
    const bool readOk = seekFile(f, entry.offset) &&
                        std::fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
    std::fclose(f);
    if (!readOk) { err = "cannot read selected model from bank: " + entry.choice.id; return false; }
    if (crc32(bytes.data(), bytes.size()) != entry.crc32) {
        err = "model bank checksum mismatch: " + entry.choice.id;
        return false;
    }
    if (!Model::loadFromMemory(bytes.data(), bytes.size(), entry.choice.id, out, err)) return false;
    if (out.sampleRate != entry.choice.sampleRate || out.stateSize != entry.choice.stateSize ||
        out.nHeads != entry.choice.headCount) {
        err = "selected model metadata does not match the bank index: " + entry.choice.id;
        return false;
    }
    for (int y = 0; y < out.nHeads; ++y) {
        if (out.years[y] != entry.choice.years[y]) {
            err = "selected model head list does not match the bank index: " + entry.choice.id;
            return false;
        }
    }
    return true;
}

bool ModelBank::load(ModelSize size, int sampleRate, Model& out, std::string& err) const {
    const int index = find(size, sampleRate);
    if (index < 0) {
        err = std::string("model is not available: ") + modelSizeName(size) + "_" + std::to_string(sampleRate);
        return false;
    }
    return load(static_cast<size_t>(index), out, err);
}

}  // namespace pssm
