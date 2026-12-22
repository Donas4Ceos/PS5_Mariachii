// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Private SM86/SM53 Shader-Corpus Sweep & Validation Harness (`mariachii-shader-sweep`).
// Harvests 100% of unique VS, GS, FS, CS, Task, and Mesh shaders from `.mframe` captures into a
// SHA-256-deduplicated local corpus, compiles them in parallel through Mariachii's real SASS->SPIR-V
// recompiler, validates with in-process SPIRV-Tools (`SPV_ENV_VULKAN_1_3`), and optionally runs
// headless Vulkan `vkCreateShaderModule` / `vkCreateComputePipelines` under Khronos validation.

#include <vulkan/vulkan.h>

#include "gpu/gmmu_table.h"
#include "gpu/mframe.h"
#include "shader/lichii_sass_bridge.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#pragma GCC diagnostic pop

#include <spirv-tools/libspirv.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using namespace mariachii;

namespace {

constexpr uint64_t kHarvestArenaSize = 0x4000000000ull; // 256 GiB sparse virtual reservation
constexpr uint64_t kWorkerArenaSize = 32ull * 1024ull * 1024ull;
constexpr uint64_t kSlot0Base = 0x00100000ull; // VS / Task / CS (4 MiB)
constexpr uint64_t kSlot1Base = 0x00500000ull; // GS / Mesh      (4 MiB)
constexpr uint64_t kSlot2Base = 0x00900000ull; // FS             (4 MiB)
constexpr uint64_t kSlot3Base = 0x00D00000ull; // mesh_prim_hdr  (80 bytes)
constexpr uint64_t kMaxSlotBytes = 0x00300000ull; // 3 MiB code + >=1 MiB zero tail
constexpr uint64_t kMinGuestCpuVa = 0x100000ull;
constexpr uint32_t kAmpereGfxHdrBytes = 128u;
constexpr uint32_t kMaxwellGfxHdrBytes = 80u;
constexpr uint32_t kMaxwellMaxExtractBytes = 65536u;

// Disk cache constants matching shader/lichii_sass_bridge.cpp (sw2_spirv_v6.{bin,idx}).
constexpr uint32_t kSpirvDiskMagic = 0x53505632u; // "SPV2"
constexpr uint32_t kSpirvDiskVersion = 5u;
constexpr uint8_t kBoundedGraphicsFootprint = 8u;
constexpr uint64_t kMaxCacheRecordBytes = 64ull * 1024ull * 1024ull;
constexpr uint32_t kZstdMagic = 0xFD2FB528u;

struct DiskRecHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t kind; // 1 = graphics pair, 2 = compute, 3 = mesh bundle
    uint32_t payload_bytes;
    uint64_t checksum;
    uint64_t k0;
    uint64_t k1;
};

struct DiskIdxRec {
    uint32_t kind;
    uint32_t payload_bytes;
    uint64_t payload_off;
    uint64_t checksum;
    uint64_t k0;
    uint64_t k1;
};
static_assert(sizeof(DiskIdxRec) == 40);

struct CachedEnvProbe {
    uint8_t kind;
    uint8_t st_idx;
    uint16_t cbuf_idx;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t result;
};
static_assert(sizeof(CachedEnvProbe) == 16);

struct Hash128 {
    uint64_t k0 = 0xCBF29CE484222325ull;
    uint64_t k1 = 0x9E3779B97F4A7C15ull;

    void MixBytes(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        while (i + 8u <= len) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            k0 = (k0 ^ w) * 0x100000001B3ull;
            k1 = (k1 ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
            k1 ^= k1 >> 31;
            i += 8u;
        }
        while (i < len) {
            k0 = (k0 ^ p[i]) * 0x100000001B3ull;
            k1 = (k1 ^ (static_cast<uint64_t>(p[i]) + 0x9E3779B9ull)) * 0x94D049BB133111EBull;
            ++i;
        }
    }
};

uint64_t ChecksumPayload(const uint8_t* data, size_t len) {
    Hash128 h{};
    h.MixBytes(data, len);
    return h.k0 ^ h.k1;
}

// -----------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256
// -----------------------------------------------------------------------------
struct Sha256 {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t block[64]{};
    uint64_t total_bytes = 0;
    size_t buf_len = 0;

    static uint32_t Rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void Compress(const uint8_t* p) {
        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4u]) << 24) |
                   (static_cast<uint32_t>(p[i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(p[i * 4u + 2u]) << 8) |
                   static_cast<uint32_t>(p[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = Rotr(w[i - 15u], 7u) ^ Rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = Rotr(w[i - 2u], 17u) ^ Rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = Rotr(e, 6u) ^ Rotr(e, 11u) ^ Rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kRound[i] + w[i];
            const uint32_t S0 = Rotr(a, 2u) ^ Rotr(a, 13u) ^ Rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void Update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bytes += static_cast<uint64_t>(len);
        while (len > 0u) {
            const size_t take = std::min(len, 64u - buf_len);
            std::memcpy(block + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64u) {
                Compress(block);
                buf_len = 0u;
            }
        }
    }

    std::string FinalHex() {
        const uint64_t bits = total_bytes * 8ull;
        const uint8_t pad = 0x80u;
        Update(&pad, 1u);
        const uint8_t zero = 0u;
        while (buf_len != 56u) {
            Update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (size_t i = 0; i < 8u; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56u - i * 8u)) & 0xFFu);
        }
        // Append directly without changing total_bytes logic.
        std::memcpy(block + 56u, len_be, 8u);
        Compress(block);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (size_t i = 0; i < 8u; ++i) {
            for (size_t j = 0; j < 4u; ++j) {
                const uint8_t byte = static_cast<uint8_t>((state[i] >> (24u - j * 8u)) & 0xFFu);
                out[(i * 4u + j) * 2u] = kHex[byte >> 4];
                out[(i * 4u + j) * 2u + 1u] = kHex[byte & 0xFu];
            }
        }
        return out;
    }

    static std::string Hex(const void* data, size_t len) {
        Sha256 h;
        h.Update(data, len);
        return h.FinalHex();
    }
};

std::string BytesToHex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2u] = kHex[data[i] >> 4];
        out[i * 2u + 1u] = kHex[data[i] & 0xFu];
    }
    return out;
}

int HexNibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::vector<uint8_t> HexToBytes(const std::string& hex) {
    if ((hex.size() & 1u) != 0u) return {};
    std::vector<uint8_t> out(hex.size() / 2u);
    for (size_t i = 0; i < out.size(); ++i) {
        const int hi = HexNibble(hex[i * 2u]);
        const int lo = HexNibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) return {};
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Minimal JSON parser & writer (zero external deps)
// -----------------------------------------------------------------------------
struct JsonValue {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue* Get(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string GetString(const std::string& key, const std::string& def = "") const {
        const auto* v = Get(key);
        return (v && v->kind == Kind::String) ? v->s : def;
    }
    bool GetBool(const std::string& key, bool def = false) const {
        const auto* v = Get(key);
        return (v && v->kind == Kind::Bool) ? v->b : def;
    }
    uint64_t GetU64(const std::string& key, uint64_t def = 0u) const {
        const auto* v = Get(key);
        if (!v) return def;
        if (v->kind == Kind::Int) return static_cast<uint64_t>(v->i);
        if (v->kind == Kind::Double) return static_cast<uint64_t>(v->d);
        return def;
    }
    uint32_t GetU32(const std::string& key, uint32_t def = 0u) const {
        return static_cast<uint32_t>(GetU64(key, def));
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& in) : s_(in) {}

    bool Parse(JsonValue* out) {
        SkipWs();
        if (!ParseValue(out)) return false;
        SkipWs();
        return pos_ == s_.size();
    }

private:
    void SkipWs() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool Match(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s_.compare(pos_, n, lit) != 0) return false;
        pos_ += n;
        return true;
    }

    bool ParseString(std::string* out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out->clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                case '"': out->push_back('"'); break;
                case '\\': out->push_back('\\'); break;
                case '/': out->push_back('/'); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    if (pos_ + 4u > s_.size()) return false;
                    uint32_t cp = 0;
                    for (size_t k = 0; k < 4u; ++k) {
                        const int nib = HexNibble(s_[pos_ + k]);
                        if (nib < 0) return false;
                        cp = (cp << 4) | static_cast<uint32_t>(nib);
                    }
                    pos_ += 4u;
                    if (cp < 0x80u) {
                        out->push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out->push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out->push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out->push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out->push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default: return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }

    bool ParseNumber(JsonValue* out) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        if (is_float) {
            out->kind = JsonValue::Kind::Double;
            out->d = std::strtod(tok.c_str(), &endp);
            return endp != nullptr && *endp == '\0';
        }
        if (!tok.empty() && tok[0] == '-') {
            out->kind = JsonValue::Kind::Int;
            out->i = std::strtoll(tok.c_str(), &endp, 10);
            return endp != nullptr && *endp == '\0';
        }
        const unsigned long long uv = std::strtoull(tok.c_str(), &endp, 10);
        if (endp == nullptr || *endp != '\0') return false;
        out->kind = JsonValue::Kind::Int;
        out->i = static_cast<int64_t>(uv);
        return true;
    }

    bool ParseValue(JsonValue* out) {
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '"') {
            out->kind = JsonValue::Kind::String;
            return ParseString(&out->s);
        }
        if (c == '{') {
            ++pos_;
            out->kind = JsonValue::Kind::Object;
            out->obj.clear();
            SkipWs();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                SkipWs();
                std::string k;
                if (!ParseString(&k)) return false;
                SkipWs();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                SkipWs();
                JsonValue v;
                if (!ParseValue(&v)) return false;
                out->obj[std::move(k)] = std::move(v);
                SkipWs();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == '}') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            out->kind = JsonValue::Kind::Array;
            out->arr.clear();
            SkipWs();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                SkipWs();
                JsonValue v;
                if (!ParseValue(&v)) return false;
                out->arr.push_back(std::move(v));
                SkipWs();
                if (pos_ >= s_.size()) return false;
                if (s_[pos_] == ']') { ++pos_; return true; }
                if (s_[pos_] != ',') return false;
                ++pos_;
            }
        }
        if (Match("true")) { out->kind = JsonValue::Kind::Bool; out->b = true; return true; }
        if (Match("false")) { out->kind = JsonValue::Kind::Bool; out->b = false; return true; }
        if (Match("null")) { out->kind = JsonValue::Kind::Null; return true; }
        return ParseNumber(out);
    }

    const std::string& s_;
    size_t pos_ = 0;
};

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

bool ReadFileBytes(const fs::path& path, std::vector<uint8_t>* out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) return false;
    out->resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(out->data()), sz);
        if (!ifs) return false;
    }
    return true;
}

bool ReadFileText(const fs::path& path, std::string* out) {
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(path, &bytes)) return false;
    out->assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return true;
}

bool WriteFileAtomic(const fs::path& path, const void* data, size_t size) {
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        if (size > 0u) ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!ofs) return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

std::string UtcNowIso() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    gmtime_r(&now, &tm_utc);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return buf;
}

// -----------------------------------------------------------------------------
// Corpus metadata schema
// -----------------------------------------------------------------------------
struct ShaderMeta {
    std::string hash;
    std::string stage; // "vs", "gs", "fs", "cs", "task", "mesh"
    uint32_t code_size = 0u;
    uint32_t workgroup_size[3]{64u, 1u, 1u};
    uint32_t shared_mem = 0xC000u;
    uint32_t local_mem = 0u;
    uint32_t qmd_major = 2u;
    bool is_maxwell_sass = false;
    uint32_t tex_cb_slot = 2u;
    bool has_tex_cb_slot = false;
    std::string origin;
    std::vector<std::string> origins;
    uint64_t gpu_va_hint = 0ull;
    uint32_t topology = 4u;
    bool depth_zero_to_one = false;
    bool y_negate = false;
    bool f2i_nan_indefinite = false;
    bool has_vtx_attribs = false;
    uint32_t vtx_attrib_regs[32]{};
    bool has_hle_draw_params = false;
    uint32_t hle_cb_bank = 0u;
    uint32_t hle_bv_off = UINT32_MAX;
    uint32_t hle_bi_off = UINT32_MAX;
    uint32_t mesh_regs[3]{};
    std::string mesh_prim_hdr_hex;
    std::string pair_vs;
    std::string pair_gs;
    std::string pair_fs;
    std::string pair_task;
    std::string pair_mesh;
};

void AddUniqueOrigin(ShaderMeta* m, const std::string& tag) {
    if (tag.empty()) return;
    if (m->origin.empty()) m->origin = tag;
    if (std::find(m->origins.begin(), m->origins.end(), tag) == m->origins.end()) {
        m->origins.push_back(tag);
    }
}

std::string SerializeMetaJson(const ShaderMeta& m) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"hash\": " << JsonEscape(m.hash) << ",\n";
    oss << "  \"stage\": " << JsonEscape(m.stage) << ",\n";
    oss << "  \"code_size\": " << m.code_size << ",\n";
    oss << "  \"workgroup_size\": [" << m.workgroup_size[0] << ", " << m.workgroup_size[1] << ", "
        << m.workgroup_size[2] << "],\n";
    oss << "  \"shared_mem\": " << m.shared_mem << ",\n";
    oss << "  \"local_mem\": " << m.local_mem << ",\n";
    oss << "  \"qmd_major\": " << m.qmd_major << ",\n";
    oss << "  \"is_maxwell_sass\": " << (m.is_maxwell_sass ? "true" : "false") << ",\n";
    oss << "  \"tex_cb_slot\": " << m.tex_cb_slot << ",\n";
    oss << "  \"has_tex_cb_slot\": " << (m.has_tex_cb_slot ? "true" : "false") << ",\n";
    oss << "  \"origin\": " << JsonEscape(m.origin) << ",\n";
    oss << "  \"origins\": [";
    for (size_t i = 0; i < m.origins.size(); ++i) {
        if (i > 0u) oss << ", ";
        oss << JsonEscape(m.origins[i]);
    }
    oss << "],\n";
    oss << "  \"gpu_va_hint\": " << m.gpu_va_hint << ",\n";
    oss << "  \"topology\": " << m.topology << ",\n";
    oss << "  \"depth_zero_to_one\": " << (m.depth_zero_to_one ? "true" : "false") << ",\n";
    oss << "  \"y_negate\": " << (m.y_negate ? "true" : "false") << ",\n";
    oss << "  \"f2i_nan_indefinite\": " << (m.f2i_nan_indefinite ? "true" : "false") << ",\n";
    oss << "  \"has_vtx_attribs\": " << (m.has_vtx_attribs ? "true" : "false") << ",\n";
    oss << "  \"vtx_attrib_regs\": [";
    for (size_t i = 0; i < 32u; ++i) {
        if (i > 0u) oss << ", ";
        oss << m.vtx_attrib_regs[i];
    }
    oss << "],\n";
    oss << "  \"has_hle_draw_params\": " << (m.has_hle_draw_params ? "true" : "false") << ",\n";
    oss << "  \"hle_cb_bank\": " << m.hle_cb_bank << ",\n";
    oss << "  \"hle_bv_off\": " << m.hle_bv_off << ",\n";
    oss << "  \"hle_bi_off\": " << m.hle_bi_off << ",\n";
    oss << "  \"mesh_regs\": [" << m.mesh_regs[0] << ", " << m.mesh_regs[1] << ", " << m.mesh_regs[2] << "],\n";
    oss << "  \"mesh_prim_hdr_hex\": " << JsonEscape(m.mesh_prim_hdr_hex) << ",\n";
    oss << "  \"pair_vs\": " << JsonEscape(m.pair_vs) << ",\n";
    oss << "  \"pair_gs\": " << JsonEscape(m.pair_gs) << ",\n";
    oss << "  \"pair_fs\": " << JsonEscape(m.pair_fs) << ",\n";
    oss << "  \"pair_task\": " << JsonEscape(m.pair_task) << ",\n";
    oss << "  \"pair_mesh\": " << JsonEscape(m.pair_mesh) << "\n";
    oss << "}\n";
    return oss.str();
}

bool ParseMetaJson(const std::string& text, ShaderMeta* m) {
    JsonValue root;
    JsonParser p(text);
    if (!p.Parse(&root) || root.kind != JsonValue::Kind::Object) return false;
    *m = ShaderMeta{};
    m->hash = root.GetString("hash");
    m->stage = root.GetString("stage");
    m->code_size = root.GetU32("code_size");
    if (const auto* wg = root.Get("workgroup_size"); wg && wg->kind == JsonValue::Kind::Array) {
        for (size_t i = 0; i < 3u && i < wg->arr.size(); ++i) {
            if (wg->arr[i].kind == JsonValue::Kind::Int) {
                m->workgroup_size[i] = static_cast<uint32_t>(wg->arr[i].i);
            }
        }
    }
    m->shared_mem = root.GetU32("shared_mem", 0xC000u);
    m->local_mem = root.GetU32("local_mem", 0u);
    m->qmd_major = root.GetU32("qmd_major", 2u);
    m->is_maxwell_sass = root.GetBool("is_maxwell_sass", false);
    m->tex_cb_slot = root.GetU32("tex_cb_slot", 2u);
    m->has_tex_cb_slot = root.GetBool("has_tex_cb_slot", false);
    m->origin = root.GetString("origin");
    if (const auto* ov = root.Get("origins"); ov && ov->kind == JsonValue::Kind::Array) {
        for (const auto& item : ov->arr) {
            if (item.kind == JsonValue::Kind::String) AddUniqueOrigin(m, item.s);
        }
    }
    AddUniqueOrigin(m, m->origin);
    m->gpu_va_hint = root.GetU64("gpu_va_hint", 0ull);
    m->topology = root.GetU32("topology", 4u);
    m->depth_zero_to_one = root.GetBool("depth_zero_to_one", false);
    m->y_negate = root.GetBool("y_negate", false);
    m->f2i_nan_indefinite = root.GetBool("f2i_nan_indefinite", false);
    m->has_vtx_attribs = root.GetBool("has_vtx_attribs", false);
    if (const auto* va = root.Get("vtx_attrib_regs"); va && va->kind == JsonValue::Kind::Array) {
        for (size_t i = 0; i < 32u && i < va->arr.size(); ++i) {
            if (va->arr[i].kind == JsonValue::Kind::Int) {
                m->vtx_attrib_regs[i] = static_cast<uint32_t>(va->arr[i].i);
            }
        }
    }
    m->has_hle_draw_params = root.GetBool("has_hle_draw_params", false);
    m->hle_cb_bank = root.GetU32("hle_cb_bank", 0u);
    m->hle_bv_off = root.GetU32("hle_bv_off", UINT32_MAX);
    m->hle_bi_off = root.GetU32("hle_bi_off", UINT32_MAX);
    if (const auto* mr = root.Get("mesh_regs"); mr && mr->kind == JsonValue::Kind::Array) {
        for (size_t i = 0; i < 3u && i < mr->arr.size(); ++i) {
            if (mr->arr[i].kind == JsonValue::Kind::Int) {
                m->mesh_regs[i] = static_cast<uint32_t>(mr->arr[i].i);
            }
        }
    }
    m->mesh_prim_hdr_hex = root.GetString("mesh_prim_hdr_hex");
    m->pair_vs = root.GetString("pair_vs");
    m->pair_gs = root.GetString("pair_gs");
    m->pair_fs = root.GetString("pair_fs");
    m->pair_task = root.GetString("pair_task");
    m->pair_mesh = root.GetString("pair_mesh");
    return !m->hash.empty() && !m->stage.empty();
}

std::vector<ShaderMeta> LoadCorpusMeta(const fs::path& corpus_dir) {
    std::vector<ShaderMeta> out;
    const fs::path blobs_dir = corpus_dir / "blobs";
    std::error_code ec;
    if (!fs::exists(blobs_dir, ec)) return out;
    for (const auto& ent : fs::directory_iterator(blobs_dir, ec)) {
        if (!ent.is_regular_file() || ent.path().extension() != ".meta") continue;
        std::string text;
        ShaderMeta m;
        if (ReadFileText(ent.path(), &text) && ParseMetaJson(text, &m)) {
            out.push_back(std::move(m));
        }
    }
    std::sort(out.begin(), out.end(), [](const ShaderMeta& a, const ShaderMeta& b) {
        return a.hash < b.hash;
    });
    return out;
}

bool WriteCorpusIndex(const fs::path& corpus_dir) {
    const auto entries = LoadCorpusMeta(corpus_dir);
    std::map<std::string, size_t> stage_counts;
    std::vector<std::string> origins;
    std::unordered_set<std::string> origin_seen;
    for (const auto& e : entries) {
        ++stage_counts[e.stage];
        for (const auto& o : e.origins) {
            if (origin_seen.insert(o).second) origins.push_back(o);
        }
    }
    std::sort(origins.begin(), origins.end());

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"version\": 1,\n";
    oss << "  \"updated_utc\": " << JsonEscape(UtcNowIso()) << ",\n";
    oss << "  \"shader_count\": " << entries.size() << ",\n";
    oss << "  \"stage_counts\": {";
    bool first = true;
    for (const auto& kv : stage_counts) {
        if (!first) oss << ", ";
        first = false;
        oss << JsonEscape(kv.first) << ": " << kv.second;
    }
    oss << "},\n";
    oss << "  \"origins\": [";
    for (size_t i = 0; i < origins.size(); ++i) {
        if (i > 0u) oss << ", ";
        oss << JsonEscape(origins[i]);
    }
    oss << "],\n";
    oss << "  \"entries\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        oss << "    {\"hash\": " << JsonEscape(e.hash)
            << ", \"stage\": " << JsonEscape(e.stage)
            << ", \"code_size\": " << e.code_size
            << ", \"is_maxwell_sass\": " << (e.is_maxwell_sass ? "true" : "false")
            << ", \"origin\": " << JsonEscape(e.origin) << "}";
        if (i + 1u < entries.size()) oss << ",";
        oss << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    const std::string body = oss.str();
    return WriteFileAtomic(corpus_dir / "index.json", body.data(), body.size());
}

bool RangePagesPresent(const std::unordered_set<uint64_t>& present_pages,
                       uint64_t cpu_va, size_t bytes) {
    if (bytes == 0u) return true;
    const uint64_t start = cpu_va & ~0xFFFull;
    const uint64_t end = (cpu_va + static_cast<uint64_t>(bytes) - 1ull) & ~0xFFFull;
    for (uint64_t p = start; p <= end; p += 4096ull) {
        if (present_pages.find(p) == present_pages.end()) return false;
    }
    return true;
}

std::vector<uint8_t> ExtractShaderBytes(const uint8_t* fastmem,
                                        const std::unordered_set<uint64_t>& present_pages,
                                        uint64_t cpu_va, bool is_compute, bool is_maxwell) {
    if (cpu_va < kMinGuestCpuVa || cpu_va >= kHarvestArenaSize) return {};
    if (is_maxwell) {
        const uint32_t hdr = is_compute ? 0u : kMaxwellGfxHdrBytes;
        if (!RangePagesPresent(present_pages, cpu_va, hdr + 8u)) return {};
        const uint64_t end_lim = std::min<uint64_t>(kHarvestArenaSize, cpu_va + kMaxwellMaxExtractBytes);
        uint64_t cur = cpu_va + hdr;
        while (cur + 4096ull <= end_lim) {
            const uint64_t pg = cur & ~0xFFFull;
            if (present_pages.find(pg) == present_pages.end()) break;
            cur = pg + 4096ull;
        }
        const uint64_t tail_pg = cur & ~0xFFFull;
        if (present_pages.find(tail_pg) == present_pages.end()) {
            cur = tail_pg;
        } else {
            cur = std::min<uint64_t>(end_lim, tail_pg + 4096ull);
        }
        if (cur <= cpu_va + hdr) return {};
        const size_t sz = static_cast<size_t>(cur - cpu_va);
        return std::vector<uint8_t>(fastmem + cpu_va, fastmem + cpu_va + sz);
    }

    const uint32_t hdr = is_compute ? 0u : kAmpereGfxHdrBytes;
    if (cpu_va + hdr + sizeof(Shader::Ampere::Instruction) > kHarvestArenaSize) return {};
    if (!RangePagesPresent(present_pages, cpu_va, hdr)) return {};

    Shader::Ampere::ProgramCaptureState state{};
    const uint32_t max_insns = Shader::Ampere::ProgramCaptureState::MaximumInstructions;
    bool completed = false;
    uint32_t count = 0u;
    for (uint32_t idx = 0u; idx < max_insns; ++idx) {
        const uint64_t insn_va = cpu_va + hdr + static_cast<uint64_t>(idx) * 16ull;
        if (insn_va + 16ull > kHarvestArenaSize) break;
        if (!RangePagesPresent(present_pages, insn_va, 16u)) break;
        Shader::Ampere::Instruction insn{};
        std::memcpy(&insn, fastmem + insn_va, sizeof(insn));
        count = idx + 1u;
        const auto res = state.Observe(insn, idx);
        if (res == Shader::Ampere::ProgramCaptureState::Result::Complete) {
            completed = true;
            break;
        }
        if (res == Shader::Ampere::ProgramCaptureState::Result::InvalidTarget) {
            break;
        }
    }
    if (!completed || count == 0u) return {};
    const size_t total = static_cast<size_t>(hdr) + static_cast<size_t>(count) * 16u;
    return std::vector<uint8_t>(fastmem + cpu_va, fastmem + cpu_va + total);
}

struct HarvestStats {
    size_t added = 0;
    size_t duplicates = 0;
    size_t skipped = 0;
    std::map<std::string, size_t> added_by_stage;
};

std::string StoreBlobAndMeta(const fs::path& blobs_dir,
                             const std::vector<uint8_t>& code,
                             ShaderMeta meta,
                             HarvestStats* stats) {
    if (code.empty()) {
        if (stats) ++stats->skipped;
        return {};
    }
    meta.hash = Sha256::Hex(code.data(), code.size());
    meta.code_size = static_cast<uint32_t>(code.size());
    AddUniqueOrigin(&meta, meta.origin);

    const fs::path bin_path = blobs_dir / (meta.hash + ".bin");
    const fs::path meta_path = blobs_dir / (meta.hash + ".meta");
    std::error_code ec;
    if (!fs::exists(bin_path, ec)) {
        if (!WriteFileAtomic(bin_path, code.data(), code.size())) {
            std::fprintf(stderr, "shader-sweep: failed to write %s\n", bin_path.c_str());
            if (stats) ++stats->skipped;
            return {};
        }
        const std::string json = SerializeMetaJson(meta);
        if (!WriteFileAtomic(meta_path, json.data(), json.size())) {
            std::fprintf(stderr, "shader-sweep: failed to write %s\n", meta_path.c_str());
            if (stats) ++stats->skipped;
            return {};
        }
        if (stats) {
            ++stats->added;
            ++stats->added_by_stage[meta.stage];
        }
        return meta.hash;
    }

    // Existing blob: preserve raw bytes, merge origin and any newly discovered peer hashes.
    std::string existing_text;
    ShaderMeta existing;
    if (ReadFileText(meta_path, &existing_text) && ParseMetaJson(existing_text, &existing)) {
        bool dirty = false;
        const size_t before_origins = existing.origins.size();
        for (const auto& o : meta.origins) AddUniqueOrigin(&existing, o);
        if (existing.origins.size() != before_origins) dirty = true;
        auto fill_if_empty = [&](std::string& dst, const std::string& src) {
            if (dst.empty() && !src.empty()) {
                dst = src;
                dirty = true;
            }
        };
        fill_if_empty(existing.pair_vs, meta.pair_vs);
        fill_if_empty(existing.pair_gs, meta.pair_gs);
        fill_if_empty(existing.pair_fs, meta.pair_fs);
        fill_if_empty(existing.pair_task, meta.pair_task);
        fill_if_empty(existing.pair_mesh, meta.pair_mesh);
        if (existing.mesh_prim_hdr_hex.empty() && !meta.mesh_prim_hdr_hex.empty()) {
            existing.mesh_prim_hdr_hex = meta.mesh_prim_hdr_hex;
            dirty = true;
        }
        if (dirty) {
            const std::string json = SerializeMetaJson(existing);
            WriteFileAtomic(meta_path, json.data(), json.size());
        }
    } else {
        const std::string json = SerializeMetaJson(meta);
        WriteFileAtomic(meta_path, json.data(), json.size());
    }
    if (stats) ++stats->duplicates;
    return meta.hash;
}

int HarvestMframe(const fs::path& mframe_path, const fs::path& corpus_dir, const std::string& origin_arg) {
    gpu::MframeData mf;
    if (!gpu::LoadMframeFromFile(mframe_path.c_str(), &mf)) {
        std::fprintf(stderr, "shader-sweep: failed to load .mframe: %s\n", mframe_path.c_str());
        return 1;
    }
    const std::string origin = origin_arg.empty() ? mframe_path.filename().string() : origin_arg;
    const fs::path blobs_dir = corpus_dir / "blobs";
    std::error_code ec;
    fs::create_directories(blobs_dir, ec);
    if (ec) {
        std::fprintf(stderr, "shader-sweep: cannot create %s: %s\n", blobs_dir.c_str(), ec.message().c_str());
        return 1;
    }

    void* fm_raw = mmap(nullptr, kHarvestArenaSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (fm_raw == MAP_FAILED) {
        std::fprintf(stderr, "shader-sweep: mmap 256 GiB sparse arena failed\n");
        return 1;
    }
    auto* fastmem = static_cast<uint8_t*>(fm_raw);
    std::unordered_set<uint64_t> present_pages;
    present_pages.reserve(mf.pages.size() * 2u + 16u);
    for (const auto& pg : mf.pages) {
        if (pg.cpu_va >= kMinGuestCpuVa && pg.cpu_va + 4096ull < kHarvestArenaSize) {
            std::memcpy(fastmem + pg.cpu_va, pg.data, 4096u);
            present_pages.insert(pg.cpu_va & ~0xFFFull);
        }
    }

    gpu::GmmuTable gmmu;
    for (const auto& m : mf.gmmu_maps) gmmu.AddMap(m, false);
    gmmu.BumpTlbEpoch();

    HarvestStats stats{};
    std::unordered_map<uint64_t, std::string> seen_stage_hash; // mixed(va, stage, maxwell) -> hash
    auto stage_key = [](uint64_t gpu_va, uint32_t stage_id, bool is_maxwell) -> uint64_t {
        return (gpu_va * 0x9e3779b97f4a7c15ull) ^ (static_cast<uint64_t>(stage_id) << 56) ^
               (is_maxwell ? 1ull : 0ull);
    };

    // 100% of draws (no 64-pair cap!)
    for (size_t di = 0; di < mf.draws.size(); ++di) {
        const auto& d = mf.draws[di];
        const gpu::DrawResources* dr = (di < mf.draw_res.size()) ? &mf.draw_res[di] : nullptr;
        const bool is_maxwell = dr ? dr->is_maxwell_sass : false;
        const uint32_t tex_cb_slot = dr ? static_cast<uint32_t>(dr->tex_cb_slot) : 2u;
        const bool has_tex_cb_slot = (dr != nullptr);

        auto make_base_meta = [&](const char* st, uint64_t va) {
            ShaderMeta m{};
            m.stage = st;
            m.is_maxwell_sass = is_maxwell;
            m.tex_cb_slot = tex_cb_slot;
            m.has_tex_cb_slot = has_tex_cb_slot;
            m.origin = origin;
            m.gpu_va_hint = va;
            m.topology = d.topology;
            m.depth_zero_to_one = (d.draw_flags & (1u << 10)) != 0u;
            m.y_negate = (d.draw_flags & (1u << 31)) != 0u;
            if (dr != nullptr) {
                m.f2i_nan_indefinite = (dr->f2i_nan_indefinite != 0u);
                m.has_vtx_attribs = true;
                std::memcpy(m.vtx_attrib_regs, dr->State().vtx_attrib_regs, sizeof(m.vtx_attrib_regs));
                if (dr->hle_bv_off != UINT32_MAX || dr->hle_bi_off != UINT32_MAX) {
                    m.has_hle_draw_params = true;
                    m.hle_cb_bank = dr->hle_cb_bank;
                    m.hle_bv_off = dr->hle_bv_off;
                    m.hle_bi_off = dr->hle_bi_off;
                }
            }
            return m;
        };

        auto extract_and_hash = [&](uint64_t gpu_va, uint32_t stage_id,
                                    std::vector<uint8_t>* out_bytes) -> std::string {
            if (gpu_va == 0ull) return {};
            const uint64_t sk = stage_key(gpu_va, stage_id, is_maxwell);
            if (const auto it = seen_stage_hash.find(sk); it != seen_stage_hash.end()) {
                return it->second;
            }
            const uint64_t cpu_va = gmmu.TranslateMapped(gpu_va);
            if (cpu_va < kMinGuestCpuVa) {
                ++stats.skipped;
                return {};
            }
            auto bytes = ExtractShaderBytes(fastmem, present_pages, cpu_va, stage_id == 6u, is_maxwell);
            if (bytes.empty()) {
                ++stats.skipped;
                return {};
            }
            const std::string h = Sha256::Hex(bytes.data(), bytes.size());
            if (out_bytes) *out_bytes = std::move(bytes);
            seen_stage_hash.emplace(sk, h);
            return h;
        };

        if (dr != nullptr && dr->is_mesh_draw) {
            const auto& mi = dr->Mesh();
            std::vector<uint8_t> task_bytes, mesh_bytes, fs_bytes;
            std::string h_task, h_mesh, h_fs;
            if (dr->mesh_has_task && mi.task_gpu_va != 0ull) {
                h_task = extract_and_hash(mi.task_gpu_va, 7u, &task_bytes);
            }
            h_mesh = extract_and_hash(mi.mesh_gpu_va, 8u, &mesh_bytes);
            h_fs = extract_and_hash(d.fs_gpu_va, 5u, &fs_bytes);

            std::string prim_hdr_hex;
            if (mi.mesh_prim_hdr_va != 0ull) {
                const uint64_t hcpu = gmmu.TranslateMapped(mi.mesh_prim_hdr_va);
                if (hcpu >= kMinGuestCpuVa && hcpu + 80ull <= kHarvestArenaSize &&
                    RangePagesPresent(present_pages, hcpu, 80u)) {
                    prim_hdr_hex = BytesToHex(fastmem + hcpu, 80u);
                }
            }
            auto fill_mesh_meta = [&](ShaderMeta& m) {
                std::memcpy(m.mesh_regs, mi.mesh_regs, sizeof(m.mesh_regs));
                m.mesh_prim_hdr_hex = prim_hdr_hex;
                m.pair_task = h_task;
                m.pair_mesh = h_mesh;
                m.pair_fs = h_fs;
            };
            if (!task_bytes.empty()) {
                ShaderMeta m = make_base_meta("task", mi.task_gpu_va);
                fill_mesh_meta(m);
                StoreBlobAndMeta(blobs_dir, task_bytes, std::move(m), &stats);
            }
            if (!mesh_bytes.empty()) {
                ShaderMeta m = make_base_meta("mesh", mi.mesh_gpu_va);
                fill_mesh_meta(m);
                StoreBlobAndMeta(blobs_dir, mesh_bytes, std::move(m), &stats);
            }
            if (!fs_bytes.empty()) {
                ShaderMeta m = make_base_meta("fs", d.fs_gpu_va);
                fill_mesh_meta(m);
                StoreBlobAndMeta(blobs_dir, fs_bytes, std::move(m), &stats);
            }
            continue;
        }

        std::vector<uint8_t> vs_bytes, gs_bytes, fs_bytes;
        const std::string h_vs = extract_and_hash(d.vs_gpu_va, 1u, &vs_bytes);
        const std::string h_gs = (dr != nullptr && dr->gs_gpu_va != 0ull)
                                     ? extract_and_hash(dr->gs_gpu_va, 4u, &gs_bytes)
                                     : std::string{};
        const std::string h_fs = extract_and_hash(d.fs_gpu_va, 5u, &fs_bytes);

        auto fill_pair = [&](ShaderMeta& m) {
            m.pair_vs = h_vs;
            m.pair_gs = h_gs;
            m.pair_fs = h_fs;
        };
        if (!vs_bytes.empty()) {
            ShaderMeta m = make_base_meta("vs", d.vs_gpu_va);
            fill_pair(m);
            StoreBlobAndMeta(blobs_dir, vs_bytes, std::move(m), &stats);
        }
        if (!gs_bytes.empty()) {
            ShaderMeta m = make_base_meta("gs", dr->gs_gpu_va);
            fill_pair(m);
            StoreBlobAndMeta(blobs_dir, gs_bytes, std::move(m), &stats);
        }
        if (!fs_bytes.empty()) {
            ShaderMeta m = make_base_meta("fs", d.fs_gpu_va);
            fill_pair(m);
            StoreBlobAndMeta(blobs_dir, fs_bytes, std::move(m), &stats);
        }
    }

    // 100% of compute dispatches
    for (const auto& c : mf.computes) {
        if (c.code_va == 0ull) continue;
        const uint64_t cpu_va = gmmu.TranslateMapped(c.code_va);
        if (cpu_va < kMinGuestCpuVa) {
            ++stats.skipped;
            continue;
        }
        auto bytes = ExtractShaderBytes(fastmem, present_pages, cpu_va, true, c.is_maxwell_sass);
        if (bytes.empty()) {
            ++stats.skipped;
            continue;
        }
        ShaderMeta m{};
        m.stage = "cs";
        m.workgroup_size[0] = c.block[0] > 0u ? c.block[0] : 64u;
        m.workgroup_size[1] = c.block[1] > 0u ? c.block[1] : 1u;
        m.workgroup_size[2] = c.block[2] > 0u ? c.block[2] : 1u;
        m.shared_mem = c.shared_mem;
        m.local_mem = c.local_mem;
        m.qmd_major = c.qmd_major;
        m.is_maxwell_sass = c.is_maxwell_sass;
        m.tex_cb_slot = c.tex_cb_slot;
        m.has_tex_cb_slot = true;
        m.origin = origin;
        m.gpu_va_hint = c.code_va;
        StoreBlobAndMeta(blobs_dir, bytes, std::move(m), &stats);
    }

    munmap(fm_raw, kHarvestArenaSize);
    if (!WriteCorpusIndex(corpus_dir)) {
        std::fprintf(stderr, "shader-sweep: failed to write index.json\n");
        return 1;
    }

    std::printf("HARVEST %s -> %s: +%zu new, %zu dup, %zu skipped",
                mframe_path.c_str(), corpus_dir.c_str(),
                stats.added, stats.duplicates, stats.skipped);
    for (const auto& kv : stats.added_by_stage) {
        std::printf(" %s=%zu", kv.first.c_str(), kv.second);
    }
    std::printf("\n");
    return 0;
}

// -----------------------------------------------------------------------------
// In-process SPIR-V validation
// -----------------------------------------------------------------------------
bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out) {
    if (words.empty()) {
        if (err_out) *err_out = "empty spirv";
        return false;
    }
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
        if (err_out) {
            *err_out += "line " + std::to_string(pos.line) + ": " + (msg ? msg : "") + "; ";
        }
    });
    spvtools::ValidatorOptions opts;
    opts.SetUniformBufferStandardLayout(true);
    opts.SetScalarBlockLayout(true);
    return tools.Validate(words.data(), words.size(), opts);
}

// -----------------------------------------------------------------------------
// Optional headless Vulkan 1.3 verifier for --vk-compile
// -----------------------------------------------------------------------------
struct VkVerifier {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger = nullptr;
    std::mutex mtx;
    std::string active_errors;
    bool capturing = false;
    bool is_radv = false;
    uint32_t subgroup_size = 32u;
    std::string device_name;

    static VKAPI_ATTR VkBool32 VKAPI_CALL DebugCb(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT,
        const VkDebugUtilsMessengerCallbackDataEXT* data,
        void* user_data) {
        auto* self = static_cast<VkVerifier*>(user_data);
        if (self != nullptr && self->capturing &&
            (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0u &&
            data != nullptr && data->pMessage != nullptr) {
            if (!self->active_errors.empty()) self->active_errors += " | ";
            self->active_errors += data->pMessage;
        }
        return VK_FALSE;
    }

    bool Init() {
        uint32_t inst_ext_cnt = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_cnt, nullptr);
        std::vector<VkExtensionProperties> inst_exts(inst_ext_cnt);
        vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_cnt, inst_exts.data());
        bool has_debug_utils = false;
        for (const auto& e : inst_exts) {
            if (std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
                has_debug_utils = true;
            }
        }
        std::vector<const char*> req_inst_exts;
        if (has_debug_utils) req_inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "mariachii-shader-sweep";
        app.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        ici.enabledExtensionCount = static_cast<uint32_t>(req_inst_exts.size());
        ici.ppEnabledExtensionNames = req_inst_exts.empty() ? nullptr : req_inst_exts.data();
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
            std::fprintf(stderr, "shader-sweep: vkCreateInstance failed\n");
            return false;
        }

        if (has_debug_utils) {
            auto create_dbg = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
            destroy_messenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (create_dbg != nullptr) {
                VkDebugUtilsMessengerCreateInfoEXT dci{};
                dci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
                dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
                dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
                dci.pfnUserCallback = DebugCb;
                dci.pUserData = this;
                (void)create_dbg(instance, &dci, nullptr, &messenger);
            }
        }

        uint32_t pd_cnt = 0;
        vkEnumeratePhysicalDevices(instance, &pd_cnt, nullptr);
        if (pd_cnt == 0u) {
            std::fprintf(stderr, "shader-sweep: no Vulkan physical devices found\n");
            return false;
        }
        std::vector<VkPhysicalDevice> pds(pd_cnt);
        vkEnumeratePhysicalDevices(instance, &pd_cnt, pds.data());
        phys = pds[0];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            std::fprintf(stderr, "shader-sweep: selected device does not support Vulkan 1.3 (%s)\n",
                         props.deviceName);
            return false;
        }
        device_name = props.deviceName;
        is_radv = (std::strstr(props.deviceName, "AMD") != nullptr ||
                   std::strstr(props.deviceName, "Radeon") != nullptr);
        subgroup_size = is_radv ? 64u : (std::strstr(props.deviceName, "llvmpipe") ? 8u : 32u);

        uint32_t qf_cnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_cnt, qfs.data());
        uint32_t qf = 0u;
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) { qf = i; break; }
        }

        uint32_t dev_ext_cnt = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &dev_ext_cnt, nullptr);
        std::vector<VkExtensionProperties> dev_exts(dev_ext_cnt);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &dev_ext_cnt, dev_exts.data());
        auto has_ext = [&](const char* name) {
            for (const auto& e : dev_exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };
        std::vector<const char*> req_dev_exts;
        const bool has_xfb = has_ext(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        const bool has_max_reconv = has_ext(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
        const bool has_explicit_smem = has_ext(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        if (has_xfb) req_dev_exts.push_back(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        if (has_max_reconv) req_dev_exts.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
        if (has_explicit_smem) req_dev_exts.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);

        // Query & enable all supported features matching Mariachii's SPIR-V requirements.
        VkPhysicalDeviceTransformFeedbackFeaturesEXT f_xfb{};
        f_xfb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_mr{};
        f_mr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR f_wme{};
        f_wme.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

        void** tail = &f2.pNext;
        auto chain = [&](void* s, void** next_slot) {
            *tail = s;
            tail = next_slot;
        };
        chain(&f11, &f11.pNext);
        chain(&f12, &f12.pNext);
        chain(&f13, &f13.pNext);
        if (has_xfb) chain(&f_xfb, &f_xfb.pNext);
        if (has_max_reconv) chain(&f_mr, &f_mr.pNext);
        if (has_explicit_smem) chain(&f_wme, &f_wme.pNext);
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qf;
        qci.queueCount = 1u;
        qci.pQueuePriorities = &prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f2;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(req_dev_exts.size());
        dci.ppEnabledExtensionNames = req_dev_exts.empty() ? nullptr : req_dev_exts.data();
        if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) {
            std::fprintf(stderr, "shader-sweep: vkCreateDevice failed\n");
            return false;
        }
        return true;
    }

    static VkDescriptorType ToVkDescriptorType(uint32_t t) {
        switch (t) {
        case 0u: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case 1u: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case 2u: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        case 3u: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        case 4u: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        case 5u: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        default: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        }
    }

    bool CheckModules(const std::vector<const std::vector<uint32_t>*>& modules,
                      const std::vector<shader::DescriptorBindingSpec>* cs_bindings,
                      std::string* err_out) {
        std::lock_guard<std::mutex> lk(mtx);
        active_errors.clear();
        capturing = true;
        bool ok = true;

        std::vector<VkShaderModule> created;
        created.reserve(modules.size());
        for (const auto* spv : modules) {
            if (spv == nullptr || spv->empty()) continue;
            VkShaderModuleCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            ci.codeSize = spv->size() * sizeof(uint32_t);
            ci.pCode = spv->data();
            VkShaderModule mod = VK_NULL_HANDLE;
            const VkResult res = vkCreateShaderModule(device, &ci, nullptr, &mod);
            if (res != VK_SUCCESS || mod == VK_NULL_HANDLE) {
                ok = false;
                if (err_out) *err_out += "vkCreateShaderModule failed (" + std::to_string(static_cast<int>(res)) + "); ";
            } else {
                created.push_back(mod);
            }
        }

        if (ok && cs_bindings != nullptr && created.size() == 1u) {
            std::vector<VkDescriptorSetLayoutBinding> dsl_bindings;
            dsl_bindings.reserve(cs_bindings->size());
            for (const auto& b : *cs_bindings) {
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = ToVkDescriptorType(b.type);
                lb.descriptorCount = b.count > 0u ? b.count : 1u;
                lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                dsl_bindings.push_back(lb);
            }
            VkDescriptorSetLayoutCreateInfo dslci{};
            dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            dslci.bindingCount = static_cast<uint32_t>(dsl_bindings.size());
            dslci.pBindings = dsl_bindings.empty() ? nullptr : dsl_bindings.data();
            VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
            if (vkCreateDescriptorSetLayout(device, &dslci, nullptr, &dsl) == VK_SUCCESS) {
                VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 48u};
                VkPipelineLayoutCreateInfo plci{};
                plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                plci.setLayoutCount = 1u;
                plci.pSetLayouts = &dsl;
                plci.pushConstantRangeCount = 1u;
                plci.pPushConstantRanges = &pcr;
                VkPipelineLayout pl = VK_NULL_HANDLE;
                if (vkCreatePipelineLayout(device, &plci, nullptr, &pl) == VK_SUCCESS) {
                    VkComputePipelineCreateInfo cpci{};
                    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    cpci.stage.module = created[0];
                    cpci.stage.pName = "main";
                    cpci.layout = pl;
                    VkPipeline pipe = VK_NULL_HANDLE;
                    const VkResult pres = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &pipe);
                    if (pres != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
                        ok = false;
                        if (err_out) *err_out += "vkCreateComputePipelines failed (" + std::to_string(static_cast<int>(pres)) + "); ";
                    } else {
                        vkDestroyPipeline(device, pipe, nullptr);
                    }
                    vkDestroyPipelineLayout(device, pl, nullptr);
                } else {
                    ok = false;
                    if (err_out) *err_out += "vkCreatePipelineLayout failed; ";
                }
                vkDestroyDescriptorSetLayout(device, dsl, nullptr);
            } else {
                ok = false;
                if (err_out) *err_out += "vkCreateDescriptorSetLayout failed; ";
            }
        }

        for (VkShaderModule mod : created) {
            vkDestroyShaderModule(device, mod, nullptr);
        }
        capturing = false;
        if (!active_errors.empty()) {
            ok = false;
            if (err_out) *err_out += active_errors;
        }
        return ok;
    }

    void Shutdown() {
        if (device != VK_NULL_HANDLE) {
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (messenger != VK_NULL_HANDLE && destroy_messenger != nullptr) {
            destroy_messenger(instance, messenger, nullptr);
            messenger = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    ~VkVerifier() { Shutdown(); }
};

// -----------------------------------------------------------------------------
// Sweep execution, stats & baseline diffing
// -----------------------------------------------------------------------------
struct BlobResult {
    std::string hash;
    std::string stage;
    bool compile_ok = false;
    bool spirv_val_ok = false;
    bool vk_ok = true; // true when --vk-compile disabled
    double ms = 0.0;
    std::string error;

    bool OverallOk(bool vk_enabled) const {
        return compile_ok && spirv_val_ok && (!vk_enabled || vk_ok);
    }
};

struct StageStats {
    size_t total = 0;
    size_t compiled_ok = 0;
    size_t compile_fail = 0;
    size_t spirv_val_pass = 0;
    size_t spirv_val_fail = 0;
    size_t vk_pass = 0;
    size_t vk_fail = 0;
    double total_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    std::vector<double> durations;
    std::vector<std::string> failing_hashes;
};

void FinalizeStageStats(StageStats* st) {
    if (st->durations.empty()) return;
    std::sort(st->durations.begin(), st->durations.end());
    st->max_ms = st->durations.back();
    const size_t p95_idx = std::min(st->durations.size() - 1u,
                                    static_cast<size_t>(static_cast<double>(st->durations.size()) * 0.95));
    st->p95_ms = st->durations[p95_idx];
}

struct BaselineDiff {
    std::vector<std::string> regressions;
    std::vector<std::string> fixed;
    size_t compared = 0;
};

BaselineDiff ComputeBaselineDiff(const std::unordered_map<std::string, bool>& prev_ok,
                                 const std::vector<BlobResult>& results,
                                 bool vk_enabled) {
    BaselineDiff diff{};
    for (const auto& r : results) {
        const auto it = prev_ok.find(r.hash);
        if (it == prev_ok.end()) continue;
        ++diff.compared;
        const bool now_ok = r.OverallOk(vk_enabled);
        if (it->second && !now_ok) diff.regressions.push_back(r.hash);
        else if (!it->second && now_ok) diff.fixed.push_back(r.hash);
    }
    std::sort(diff.regressions.begin(), diff.regressions.end());
    std::sort(diff.fixed.begin(), diff.fixed.end());
    return diff;
}

bool LoadBaselineOkMap(const fs::path& path, std::unordered_map<std::string, bool>* out) {
    std::string text;
    if (!ReadFileText(path, &text)) return false;
    JsonValue root;
    JsonParser p(text);
    if (!p.Parse(&root) || root.kind != JsonValue::Kind::Object) return false;
    const auto* results = root.Get("results");
    if (!results || results->kind != JsonValue::Kind::Object) return false;
    out->clear();
    for (const auto& kv : results->obj) {
        if (kv.second.kind == JsonValue::Kind::Object) {
            (*out)[kv.first] = kv.second.GetBool("ok", false);
        }
    }
    return true;
}

bool StageMatchesFilter(const std::string& stage, const std::string& filter) {
    if (filter.empty() || filter == "all") return true;
    if (filter == "mesh") return stage == "mesh" || stage == "task";
    return stage == filter;
}

uint32_t StageNameToId(const std::string& stage) {
    if (stage == "vs") return 1u;
    if (stage == "gs") return 4u;
    if (stage == "fs") return 5u;
    if (stage == "cs") return 6u;
    if (stage == "task") return 7u;
    if (stage == "mesh") return 8u;
    return 6u;
}

std::string WriteSweepReportJson(const fs::path& corpus_dir,
                                 const std::string& stage_filter,
                                 bool vk_enabled,
                                 uint32_t jobs,
                                 const std::map<std::string, StageStats>& by_stage,
                                 const std::vector<BlobResult>& results,
                                 const BaselineDiff* diff) {
    size_t tot = 0, cok = 0, cfail = 0, spass = 0, sfail = 0, vpass = 0, vfail = 0;
    double tot_ms = 0.0;
    for (const auto& kv : by_stage) {
        tot += kv.second.total;
        cok += kv.second.compiled_ok;
        cfail += kv.second.compile_fail;
        spass += kv.second.spirv_val_pass;
        sfail += kv.second.spirv_val_fail;
        vpass += kv.second.vk_pass;
        vfail += kv.second.vk_fail;
        tot_ms += kv.second.total_ms;
    }

    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"timestamp_utc\": " << JsonEscape(UtcNowIso()) << ",\n";
    oss << "  \"corpus\": " << JsonEscape(corpus_dir.string()) << ",\n";
    oss << "  \"stage_filter\": " << JsonEscape(stage_filter) << ",\n";
    oss << "  \"vk_compile\": " << (vk_enabled ? "true" : "false") << ",\n";
    oss << "  \"jobs\": " << jobs << ",\n";
    oss << "  \"total\": " << tot << ",\n";
    oss << "  \"compiled_ok\": " << cok << ",\n";
    oss << "  \"compile_fail\": " << cfail << ",\n";
    oss << "  \"spirv_val_pass\": " << spass << ",\n";
    oss << "  \"spirv_val_fail\": " << sfail << ",\n";
    oss << "  \"vk_pass\": " << vpass << ",\n";
    oss << "  \"vk_fail\": " << vfail << ",\n";
    oss << "  \"total_ms\": " << tot_ms << ",\n";
    oss << "  \"stages\": {\n";
    size_t si = 0;
    for (const auto& kv : by_stage) {
        const auto& s = kv.second;
        oss << "    " << JsonEscape(kv.first) << ": {\n";
        oss << "      \"total\": " << s.total << ",\n";
        oss << "      \"compiled_ok\": " << s.compiled_ok << ",\n";
        oss << "      \"compile_fail\": " << s.compile_fail << ",\n";
        oss << "      \"spirv_val_pass\": " << s.spirv_val_pass << ",\n";
        oss << "      \"spirv_val_fail\": " << s.spirv_val_fail << ",\n";
        oss << "      \"vk_pass\": " << s.vk_pass << ",\n";
        oss << "      \"vk_fail\": " << s.vk_fail << ",\n";
        oss << "      \"total_ms\": " << s.total_ms << ",\n";
        oss << "      \"p95_ms\": " << s.p95_ms << ",\n";
        oss << "      \"max_ms\": " << s.max_ms << ",\n";
        oss << "      \"failing_hashes\": [";
        for (size_t i = 0; i < s.failing_hashes.size(); ++i) {
            if (i > 0u) oss << ", ";
            oss << JsonEscape(s.failing_hashes[i]);
        }
        oss << "]\n    }";
        if (++si < by_stage.size()) oss << ",";
        oss << "\n";
    }
    oss << "  },\n";
    if (diff != nullptr) {
        oss << "  \"baseline_compared\": " << diff->compared << ",\n";
        oss << "  \"regressions\": [";
        for (size_t i = 0; i < diff->regressions.size(); ++i) {
            if (i > 0u) oss << ", ";
            oss << JsonEscape(diff->regressions[i]);
        }
        oss << "],\n";
        oss << "  \"fixed\": [";
        for (size_t i = 0; i < diff->fixed.size(); ++i) {
            if (i > 0u) oss << ", ";
            oss << JsonEscape(diff->fixed[i]);
        }
        oss << "],\n";
    }
    oss << "  \"results\": {\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        oss << "    " << JsonEscape(r.hash) << ": {"
            << "\"stage\": " << JsonEscape(r.stage)
            << ", \"ok\": " << (r.OverallOk(vk_enabled) ? "true" : "false")
            << ", \"compile_ok\": " << (r.compile_ok ? "true" : "false")
            << ", \"spirv_val_ok\": " << (r.spirv_val_ok ? "true" : "false")
            << ", \"vk_ok\": " << (r.vk_ok ? "true" : "false")
            << ", \"ms\": " << r.ms
            << ", \"error\": " << JsonEscape(r.error.substr(0, 240u))
            << "}";
        if (i + 1u < results.size()) oss << ",";
        oss << "\n";
    }
    oss << "  }\n}\n";
    return oss.str();
}

void PrintSummaryTable(const std::map<std::string, StageStats>& by_stage, bool vk_enabled) {
    std::printf("%-6s %6s %6s %6s %7s %7s %6s %6s %9s %8s %8s\n",
                "STAGE", "TOTAL", "C_OK", "C_FAIL", "SPV_OK", "SPV_FL",
                vk_enabled ? "VK_OK" : "-", vk_enabled ? "VK_FL" : "-",
                "TOTAL_MS", "P95_MS", "MAX_MS");
    for (const auto& kv : by_stage) {
        const auto& s = kv.second;
        std::printf("%-6s %6zu %6zu %6zu %7zu %7zu %6zu %6zu %9.1f %8.2f %8.2f\n",
                    kv.first.c_str(), s.total, s.compiled_ok, s.compile_fail,
                    s.spirv_val_pass, s.spirv_val_fail,
                    vk_enabled ? s.vk_pass : static_cast<size_t>(0),
                    vk_enabled ? s.vk_fail : static_cast<size_t>(0),
                    s.total_ms, s.p95_ms, s.max_ms);
    }
}

bool LoadBlobIntoSlot(uint8_t* arena, uint64_t slot_base, const fs::path& blobs_dir,
                      const std::string& hash, uint64_t gpu_va_hint, uint64_t* out_cpu_va) {
    if (hash.empty()) return false;
    std::vector<uint8_t> bytes;
    if (!ReadFileBytes(blobs_dir / (hash + ".bin"), &bytes) || bytes.empty()) return false;
    const uint64_t align_off = gpu_va_hint & 0xFFFull;
    if (align_off + bytes.size() > kMaxSlotBytes) return false;
    const uint64_t cpu_va = slot_base + align_off;
    std::memcpy(arena + cpu_va, bytes.data(), bytes.size());
    *out_cpu_va = cpu_va;
    return true;
}

uint64_t EffectiveGpuVa(const ShaderMeta& m, uint64_t fallback_va) {
    if (m.gpu_va_hint != 0ull) return m.gpu_va_hint;
    return fallback_va;
}

int RunCorpusSweep(const fs::path& corpus_dir,
                   uint32_t jobs,
                   bool vk_compile,
                   const std::string& stage_filter,
                   const fs::path& baseline_path,
                   const fs::path& json_out_path,
                   bool strict,
                   bool radv_profile = false) {
    const auto all_meta = LoadCorpusMeta(corpus_dir);
    std::unordered_map<std::string, const ShaderMeta*> meta_by_hash;
    meta_by_hash.reserve(all_meta.size() * 2u + 1u);
    std::vector<const ShaderMeta*> targets;
    for (const auto& m : all_meta) {
        meta_by_hash[m.hash] = &m;
        if (StageMatchesFilter(m.stage, stage_filter)) targets.push_back(&m);
    }

    VkVerifier vk;
    if (vk_compile) {
        if (!vk.Init()) return 1;
        const bool eff_radv = radv_profile || vk.is_radv;
        const uint32_t eff_sg = radv_profile ? 64u : vk.subgroup_size;
        shader::SetHostShaderProfile(eff_sg, eff_radv);
        std::printf("shader-sweep: vk-compile device=%s (subgroup=%u radv=%d%s)\n",
                    vk.device_name.c_str(), eff_sg, eff_radv ? 1 : 0,
                    radv_profile ? " forced-radv-profile" : "");
    } else {
        shader::SetHostShaderProfile(64u, true);
    }

    const uint32_t worker_count = std::max(1u, std::min<uint32_t>(
        jobs > 0u ? jobs : std::max(1u, std::thread::hardware_concurrency()),
        static_cast<uint32_t>(std::max<size_t>(1u, targets.size()))));

    std::vector<BlobResult> results(targets.size());
    std::atomic<size_t> next_idx{0u};
    const fs::path blobs_dir = corpus_dir / "blobs";

    auto worker_fn = [&]() {
        void* raw = mmap(nullptr, kWorkerArenaSize, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) return;
        auto* arena = static_cast<uint8_t*>(raw);

        while (true) {
            const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= targets.size()) break;
            const ShaderMeta& m = *targets[idx];
            BlobResult r{};
            r.hash = m.hash;
            r.stage = m.stage;
            const auto t0 = std::chrono::steady_clock::now();

            // Clear only the start of the active slots (lazy zero pages stay light).
            auto apply_draw_env = [&](shader::ShaderEnvContext& env, const ShaderMeta& src) {
                env.fastmem_base = arena;
                env.topology = src.topology;
                env.depth_zero_to_one = src.depth_zero_to_one;
                env.y_negate = src.y_negate;
                env.f2i_nan_indefinite = src.f2i_nan_indefinite;
                env.is_maxwell_sass = src.is_maxwell_sass;
                env.tex_cb_slot = static_cast<uint8_t>(src.tex_cb_slot);
                env.has_tex_cb_slot = src.has_tex_cb_slot;
                if (src.has_vtx_attribs) {
                    env.has_vtx_attribs = true;
                    std::memcpy(env.vtx_attrib_regs, src.vtx_attrib_regs, sizeof(env.vtx_attrib_regs));
                }
                if (src.has_hle_draw_params) {
                    env.has_hle_draw_params = true;
                    env.hle_cb_bank = src.hle_cb_bank;
                    env.hle_bv_off = src.hle_bv_off;
                    env.hle_bi_off = src.hle_bi_off;
                }
            };

            auto zero_slot = [&](uint64_t slot_base, uint32_t approx_bytes) {
                const size_t n = std::min<size_t>(kMaxSlotBytes, static_cast<size_t>(approx_bytes) + 4096u);
                std::memset(arena + slot_base, 0, n);
            };

            std::vector<const std::vector<uint32_t>*> spv_to_check;
            std::vector<std::vector<uint32_t>> owned_spv;
            owned_spv.reserve(8u);
            const std::vector<shader::DescriptorBindingSpec>* cs_bindings = nullptr;
            std::vector<shader::DescriptorBindingSpec> owned_cs_bindings;

            if (m.stage == "cs") {
                zero_slot(kSlot0Base, m.code_size + 4096u);
                uint64_t cs_cpu = 0ull;
                if (!LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, m.hash, m.gpu_va_hint, &cs_cpu)) {
                    r.error = "failed to load cs blob";
                } else {
                    shader::ShaderEnvContext env{};
                    env.fastmem_base = arena;
                    env.workgroup_size[0] = m.workgroup_size[0] > 0u ? m.workgroup_size[0] : 64u;
                    env.workgroup_size[1] = m.workgroup_size[1] > 0u ? m.workgroup_size[1] : 1u;
                    env.workgroup_size[2] = m.workgroup_size[2] > 0u ? m.workgroup_size[2] : 1u;
                    env.shared_mem_size = m.shared_mem;
                    env.local_mem_size = m.local_mem;
                    env.is_maxwell_sass = m.is_maxwell_sass;
                    env.tex_cb_slot = static_cast<uint8_t>(m.tex_cb_slot);
                    env.has_tex_cb_slot = m.has_tex_cb_slot;
                    auto out = shader::CompileSwitch2ComputeToSpirv(
                        arena, cs_cpu, EffectiveGpuVa(m, kSlot0Base), &env);
                    if (!out.ok) {
                        r.error = out.error;
                    } else {
                        r.compile_ok = true;
                        owned_spv.push_back(std::move(out.spirv));
                        owned_cs_bindings = std::move(out.bindings);
                        spv_to_check.push_back(&owned_spv.back());
                        cs_bindings = &owned_cs_bindings;
                    }
                }
            } else if (m.stage == "task" || m.stage == "mesh") {
                const std::string& mesh_h = (m.stage == "mesh") ? m.hash : m.pair_mesh;
                const std::string& fs_h = m.pair_fs;
                const std::string& task_h = (m.stage == "task") ? m.hash : m.pair_task;
                auto mit = meta_by_hash.find(mesh_h);
                auto fit = meta_by_hash.find(fs_h);
                if (mit == meta_by_hash.end() || fit == meta_by_hash.end()) {
                    r.error = "missing mesh/fs peer in corpus";
                } else {
                    zero_slot(kSlot0Base, 65536u);
                    zero_slot(kSlot1Base, mit->second->code_size + 4096u);
                    zero_slot(kSlot2Base, fit->second->code_size + 4096u);
                    uint64_t task_cpu = 0ull, task_gva = 0ull;
                    uint64_t mesh_cpu = 0ull, fs_cpu = 0ull;
                    bool loaded_task = false;
                    if (!task_h.empty()) {
                        auto tit = meta_by_hash.find(task_h);
                        if (tit != meta_by_hash.end()) {
                            loaded_task = LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, task_h,
                                                           tit->second->gpu_va_hint, &task_cpu);
                            if (loaded_task) task_gva = EffectiveGpuVa(*tit->second, kSlot0Base);
                        }
                    }
                    const bool loaded_mesh = LoadBlobIntoSlot(arena, kSlot1Base, blobs_dir, mesh_h,
                                                              mit->second->gpu_va_hint, &mesh_cpu);
                    const bool loaded_fs = LoadBlobIntoSlot(arena, kSlot2Base, blobs_dir, fs_h,
                                                            fit->second->gpu_va_hint, &fs_cpu);
                    if (!loaded_mesh || !loaded_fs || (m.stage == "task" && !loaded_task)) {
                        r.error = "failed to load mesh bundle blobs";
                    } else {
                        shader::ShaderEnvContext env{};
                        apply_draw_env(env, m);
                        std::memcpy(env.mesh_regs, m.mesh_regs, sizeof(env.mesh_regs));
                        if (!m.mesh_prim_hdr_hex.empty()) {
                            const auto hdr = HexToBytes(m.mesh_prim_hdr_hex);
                            if (hdr.size() == 80u) {
                                std::memcpy(arena + kSlot3Base, hdr.data(), 80u);
                                env.mesh_prim_hdr_ptr = arena + kSlot3Base;
                            }
                        }
                        auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
                            arena, loaded_task ? task_cpu : 0ull, loaded_task ? task_gva : 0ull,
                            mesh_cpu, EffectiveGpuVa(*mit->second, kSlot1Base),
                            fs_cpu, EffectiveGpuVa(*fit->second, kSlot2Base), &env);
                        if (!bundle.ok) {
                            r.error = bundle.error;
                        } else {
                            r.compile_ok = true;
                            if (m.stage == "task") {
                                if (!bundle.task_cs_spirv.empty()) {
                                    owned_spv.push_back(std::move(bundle.task_cs_spirv));
                                    spv_to_check.push_back(&owned_spv.back());
                                }
                                if (!bundle.dist_cs_spirv.empty()) {
                                    owned_spv.push_back(std::move(bundle.dist_cs_spirv));
                                    spv_to_check.push_back(&owned_spv.back());
                                }
                            } else {
                                if (!bundle.mesh_cs_spirv.empty()) {
                                    owned_spv.push_back(std::move(bundle.mesh_cs_spirv));
                                    spv_to_check.push_back(&owned_spv.back());
                                }
                                if (!bundle.emul_vs_spirv.empty()) {
                                    owned_spv.push_back(std::move(bundle.emul_vs_spirv));
                                    spv_to_check.push_back(&owned_spv.back());
                                }
                            }
                        }
                    }
                }
            } else {
                // Graphics: vs, gs, fs (prefer real paired compilation when peers exist in corpus).
                const std::string vs_h = (m.stage == "vs") ? m.hash : m.pair_vs;
                const std::string gs_h = (m.stage == "gs") ? m.hash : m.pair_gs;
                const std::string fs_h = (m.stage == "fs") ? m.hash : m.pair_fs;
                auto vit = meta_by_hash.find(vs_h);
                if (vit != meta_by_hash.end()) {
                    auto git = meta_by_hash.find(gs_h);
                    auto fit = meta_by_hash.find(fs_h);
                    zero_slot(kSlot0Base, vit->second->code_size + 4096u);
                    uint64_t vs_cpu = 0ull, gs_cpu = 0ull, fs_cpu = 0ull;
                    const bool ok_vs = LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, vs_h,
                                                        vit->second->gpu_va_hint, &vs_cpu);
                    bool ok_gs = false;
                    if (git != meta_by_hash.end()) {
                        zero_slot(kSlot1Base, git->second->code_size + 4096u);
                        ok_gs = LoadBlobIntoSlot(arena, kSlot1Base, blobs_dir, gs_h,
                                                 git->second->gpu_va_hint, &gs_cpu);
                    }
                    bool ok_fs = false;
                    if (fit != meta_by_hash.end()) {
                        zero_slot(kSlot2Base, fit->second->code_size + 4096u);
                        ok_fs = LoadBlobIntoSlot(arena, kSlot2Base, blobs_dir, fs_h,
                                                 fit->second->gpu_va_hint, &fs_cpu);
                    }
                    if (!ok_vs || (m.stage == "gs" && !ok_gs) || (m.stage == "fs" && !ok_fs)) {
                        r.error = "failed to load graphics peer blobs";
                    } else {
                        shader::ShaderEnvContext env{};
                        apply_draw_env(env, m);
                        auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
                            arena, vs_cpu, EffectiveGpuVa(*vit->second, kSlot0Base),
                            ok_fs ? fs_cpu : 0ull, ok_fs ? EffectiveGpuVa(*fit->second, kSlot2Base) : 0ull,
                            &env,
                            ok_gs ? gs_cpu : 0ull, ok_gs ? EffectiveGpuVa(*git->second, kSlot1Base) : 0ull);
                        if (!pair.ok) {
                            r.error = pair.error;
                        } else {
                            r.compile_ok = true;
                            if (m.stage == "vs") owned_spv.push_back(std::move(pair.vs_spirv));
                            else if (m.stage == "gs") owned_spv.push_back(std::move(pair.gs_spirv));
                            else owned_spv.push_back(std::move(pair.fs_spirv));
                            spv_to_check.push_back(&owned_spv.back());
                        }
                    }
                } else {
                    // Fallback standalone stage compilation when no paired VS exists.
                    zero_slot(kSlot0Base, m.code_size + 4096u);
                    uint64_t cpu_va = 0ull;
                    if (!LoadBlobIntoSlot(arena, kSlot0Base, blobs_dir, m.hash, m.gpu_va_hint, &cpu_va)) {
                        r.error = "failed to load standalone blob";
                    } else {
                        auto out = shader::CompileSwitch2ShaderToSpirv(
                            arena, cpu_va, EffectiveGpuVa(m, kSlot0Base), StageNameToId(m.stage));
                        if (!out.ok) {
                            r.error = out.error;
                        } else {
                            r.compile_ok = true;
                            owned_spv.push_back(std::move(out.spirv));
                            spv_to_check.push_back(&owned_spv.back());
                        }
                    }
                }
            }

            if (r.compile_ok) {
                bool spv_all_ok = !spv_to_check.empty();
                std::string spv_err;
                for (const auto* s : spv_to_check) {
                    if (s == nullptr || !ValidateSpirv(*s, &spv_err)) {
                        spv_all_ok = false;
                    }
                }
                r.spirv_val_ok = spv_all_ok;
                if (!spv_all_ok && r.error.empty()) r.error = spv_err;

                if (vk_compile && r.spirv_val_ok) {
                    std::string vk_err;
                    r.vk_ok = vk.CheckModules(spv_to_check, cs_bindings, &vk_err);
                    if (!r.vk_ok && r.error.empty()) r.error = vk_err;
                } else if (vk_compile && !r.spirv_val_ok) {
                    r.vk_ok = false;
                }
            } else if (vk_compile) {
                r.vk_ok = false;
            }

            const auto t1 = std::chrono::steady_clock::now();
            r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            results[idx] = std::move(r);
        }

        munmap(raw, kWorkerArenaSize);
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (uint32_t w = 0u; w < worker_count; ++w) workers.emplace_back(worker_fn);
    for (auto& t : workers) t.join();

    std::map<std::string, StageStats> by_stage;
    size_t total_compile_fail = 0, total_spv_fail = 0, total_vk_fail = 0;
    for (const auto& r : results) {
        auto& st = by_stage[r.stage];
        ++st.total;
        st.total_ms += r.ms;
        st.durations.push_back(r.ms);
        if (r.compile_ok) {
            ++st.compiled_ok;
            if (r.spirv_val_ok) ++st.spirv_val_pass;
            else {
                ++st.spirv_val_fail;
                ++total_spv_fail;
                st.failing_hashes.push_back(r.hash);
            }
            if (vk_compile) {
                if (r.vk_ok) ++st.vk_pass;
                else {
                    ++st.vk_fail;
                    ++total_vk_fail;
                    if (r.spirv_val_ok) st.failing_hashes.push_back(r.hash);
                }
            }
        } else {
            ++st.compile_fail;
            ++total_compile_fail;
            st.failing_hashes.push_back(r.hash);
        }
    }
    for (auto& kv : by_stage) FinalizeStageStats(&kv.second);

    BaselineDiff diff{};
    const BaselineDiff* diff_ptr = nullptr;
    if (!baseline_path.empty()) {
        std::unordered_map<std::string, bool> prev_ok;
        if (!LoadBaselineOkMap(baseline_path, &prev_ok)) {
            std::fprintf(stderr, "shader-sweep: failed to load baseline %s\n", baseline_path.c_str());
            return 1;
        }
        diff = ComputeBaselineDiff(prev_ok, results, vk_compile);
        diff_ptr = &diff;
    }

    PrintSummaryTable(by_stage, vk_compile);
    const std::string vk_tail = vk_compile ? (" vk_fail=" + std::to_string(total_vk_fail)) : std::string{};
    std::printf("TOTAL: %zu shaders (compile_fail=%zu spirv_val_fail=%zu%s)\n",
                results.size(), total_compile_fail, total_spv_fail, vk_tail.c_str());

    if (diff_ptr != nullptr) {
        std::printf("BASELINE DIFF: compared=%zu regressions=%zu fixed=%zu\n",
                    diff_ptr->compared, diff_ptr->regressions.size(), diff_ptr->fixed.size());
        for (const auto& h : diff_ptr->regressions) {
            std::fprintf(stderr, "  REGRESSION: %s\n", h.c_str());
        }
    }

    if (!json_out_path.empty()) {
        std::error_code ec;
        if (json_out_path.has_parent_path()) fs::create_directories(json_out_path.parent_path(), ec);
        const std::string json = WriteSweepReportJson(
            corpus_dir, stage_filter, vk_compile, worker_count, by_stage, results, diff_ptr);
        if (!WriteFileAtomic(json_out_path, json.data(), json.size())) {
            std::fprintf(stderr, "shader-sweep: failed to write %s\n", json_out_path.c_str());
            return 1;
        }
    }

    if (diff_ptr != nullptr && !diff_ptr->regressions.empty()) return 1;
    if (strict && (total_spv_fail > 0u || total_vk_fail > 0u)) return 1;
    return 0;
}

// -----------------------------------------------------------------------------
// Fast parallel validator for pulled sw2_spirv_v6.{bin,idx}
// -----------------------------------------------------------------------------
struct CacheReader {
    const uint8_t* p = nullptr;
    size_t rem = 0u;

    bool ReadRaw(void* dst, size_t n) {
        if (n > rem) return false;
        if (n > 0u) std::memcpy(dst, p, n);
        p += n;
        rem -= n;
        return true;
    }
    template <typename T>
    bool ReadPod(T& v) { return ReadRaw(&v, sizeof(T)); }
    template <typename T>
    bool ReadVec(std::vector<T>& v, uint32_t max_cnt = 16u << 20) {
        uint32_t cnt = 0u;
        if (!ReadPod(cnt) || cnt > max_cnt) return false;
        if (static_cast<size_t>(cnt) * sizeof(T) > rem) return false;
        v.resize(cnt);
        return cnt == 0u || ReadRaw(v.data(), static_cast<size_t>(cnt) * sizeof(T));
    }
};

bool ExtractCacheRecordSpirvs(uint32_t kind, const std::vector<uint8_t>& raw,
                              std::vector<std::vector<uint32_t>>* out_modules) {
    CacheReader rd{raw.data(), raw.size()};
    std::vector<CachedEnvProbe> probes;
    if (!rd.ReadVec(probes, 1024u)) return false;

    if (kind == 1u) {
        std::vector<uint32_t> vs, gs, fs;
        if (!rd.ReadVec(vs) || !rd.ReadVec(gs) || !rd.ReadVec(fs)) return false;
        if (!vs.empty()) out_modules->push_back(std::move(vs));
        if (!gs.empty()) out_modules->push_back(std::move(gs));
        if (!fs.empty()) out_modules->push_back(std::move(fs));
        return true;
    }
    if (kind == 2u) {
        std::vector<uint32_t> cs;
        if (!rd.ReadVec(cs)) return false;
        if (!cs.empty()) out_modules->push_back(std::move(cs));
        return true;
    }
    if (kind == 3u) {
        uint8_t flags = 0u;
        if (!rd.ReadPod(flags) || !(flags & kBoundedGraphicsFootprint)) return false;
        std::vector<uint32_t> tcs, dcs, mcs, evs, fs;
        if (!rd.ReadVec(tcs, 4u * 1024u * 1024u) ||
            !rd.ReadVec(dcs, 4u * 1024u * 1024u) ||
            !rd.ReadVec(mcs, 4u * 1024u * 1024u) ||
            !rd.ReadVec(evs, 4u * 1024u * 1024u) ||
            !rd.ReadVec(fs, 4u * 1024u * 1024u)) {
            return false;
        }
        for (auto* v : {&tcs, &dcs, &mcs, &evs, &fs}) {
            if (!v->empty()) out_modules->push_back(std::move(*v));
        }
        return true;
    }
    return false;
}

int ValidateSpirvCache(const fs::path& bin_path, const fs::path& idx_path,
                       uint32_t jobs, const fs::path& json_out_path) {
    std::vector<uint8_t> bin_bytes;
    if (!ReadFileBytes(bin_path, &bin_bytes)) {
        std::fprintf(stderr, "shader-sweep: failed to read %s\n", bin_path.c_str());
        return 1;
    }

    struct Loc {
        uint32_t kind = 0u;
        uint32_t payload_bytes = 0u;
        uint64_t payload_off = 0ull;
        uint64_t checksum = 0ull;
        uint64_t k0 = 0ull;
        uint64_t k1 = 0ull;
    };
    std::vector<Loc> locs;
    uint64_t scanned_end = 0ull;
    std::vector<uint8_t> idx_bytes;
    if (!idx_path.empty() && ReadFileBytes(idx_path, &idx_bytes) && idx_bytes.size() >= sizeof(DiskIdxRec)) {
        const size_t nrec = idx_bytes.size() / sizeof(DiskIdxRec);
        locs.reserve(nrec);
        for (size_t i = 0; i < nrec; ++i) {
            DiskIdxRec r{};
            std::memcpy(&r, idx_bytes.data() + i * sizeof(DiskIdxRec), sizeof(r));
            if (r.kind < 1u || r.kind > 3u || r.payload_bytes == 0u ||
                r.payload_off != scanned_end + sizeof(DiskRecHdr) ||
                r.payload_off > bin_bytes.size() ||
                r.payload_bytes > bin_bytes.size() - r.payload_off) {
                break;
            }
            locs.push_back({r.kind, r.payload_bytes, r.payload_off, r.checksum, r.k0, r.k1});
            scanned_end = r.payload_off + r.payload_bytes;
        }
    }

    uint64_t off = scanned_end;
    while (off + sizeof(DiskRecHdr) <= bin_bytes.size()) {
        DiskRecHdr hdr{};
        std::memcpy(&hdr, bin_bytes.data() + off, sizeof(hdr));
        if (hdr.magic != kSpirvDiskMagic || hdr.version != kSpirvDiskVersion ||
            hdr.payload_bytes == 0u || hdr.payload_bytes > kMaxCacheRecordBytes ||
            off + sizeof(DiskRecHdr) + hdr.payload_bytes > bin_bytes.size()) {
            break;
        }
        locs.push_back({hdr.kind, hdr.payload_bytes, off + sizeof(DiskRecHdr), hdr.checksum, hdr.k0, hdr.k1});
        off += sizeof(DiskRecHdr) + hdr.payload_bytes;
    }

    const uint32_t worker_count = std::max(1u, std::min<uint32_t>(
        jobs > 0u ? jobs : std::max(1u, std::thread::hardware_concurrency()),
        static_cast<uint32_t>(std::max<size_t>(1u, locs.size()))));

    std::atomic<size_t> next_idx{0u};
    std::atomic<size_t> corrupt{0u};
    std::atomic<size_t> mod_pass{0u};
    std::atomic<size_t> mod_fail{0u};
    std::mutex fail_mtx;
    std::vector<std::string> fail_details;
    const auto t_start = std::chrono::steady_clock::now();

    auto worker = [&]() {
        std::vector<uint8_t> raw;
        while (true) {
            const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
            if (i >= locs.size()) break;
            const auto& loc = locs[i];
            const uint8_t* ptr = bin_bytes.data() + loc.payload_off;
            if (ChecksumPayload(ptr, loc.payload_bytes) != loc.checksum) {
                corrupt.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            if (loc.payload_bytes >= 4u) {
                uint32_t magic = 0u;
                std::memcpy(&magic, ptr, 4u);
                if (magic == kZstdMagic) {
                    const unsigned long long rsz = ZSTD_getFrameContentSize(ptr, loc.payload_bytes);
                    if (rsz == ZSTD_CONTENTSIZE_ERROR || rsz == ZSTD_CONTENTSIZE_UNKNOWN ||
                        rsz > kMaxCacheRecordBytes) {
                        corrupt.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    raw.resize(static_cast<size_t>(rsz));
                    const size_t dsz = ZSTD_decompress(raw.data(), raw.size(), ptr, loc.payload_bytes);
                    if (ZSTD_isError(dsz) || dsz != raw.size()) {
                        corrupt.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                } else {
                    raw.assign(ptr, ptr + loc.payload_bytes);
                }
            } else {
                corrupt.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }

            std::vector<std::vector<uint32_t>> modules;
            if (!ExtractCacheRecordSpirvs(loc.kind, raw, &modules)) {
                corrupt.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            for (size_t mi = 0; mi < modules.size(); ++mi) {
                std::string err;
                if (ValidateSpirv(modules[mi], &err)) {
                    mod_pass.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    mod_fail.fetch_add(1u, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(fail_mtx);
                    if (fail_details.size() < 32u) {
                        char hdr_buf[96];
                        std::snprintf(hdr_buf, sizeof(hdr_buf), "rec=%zu kind=%u k=%016llx%016llx mod=%zu: ",
                                      i, loc.kind, static_cast<unsigned long long>(loc.k0),
                                      static_cast<unsigned long long>(loc.k1), mi);
                        fail_details.push_back(std::string(hdr_buf) + err.substr(0, 180u));
                    }
                }
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (uint32_t w = 0u; w < worker_count; ++w) workers.emplace_back(worker);
    for (auto& t : workers) t.join();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    std::printf("CACHE VALIDATE: records=%zu corrupt=%zu spirv_pass=%zu spirv_fail=%zu (%.1f ms, %u threads)\n",
                locs.size(), corrupt.load(), mod_pass.load(), mod_fail.load(), elapsed_ms, worker_count);
    for (const auto& d : fail_details) {
        std::fprintf(stderr, "  FAIL %s\n", d.c_str());
    }

    if (!json_out_path.empty()) {
        std::ostringstream oss;
        oss << "{\n";
        oss << "  \"timestamp_utc\": " << JsonEscape(UtcNowIso()) << ",\n";
        oss << "  \"bin_path\": " << JsonEscape(bin_path.string()) << ",\n";
        oss << "  \"idx_path\": " << JsonEscape(idx_path.string()) << ",\n";
        oss << "  \"records\": " << locs.size() << ",\n";
        oss << "  \"corrupt\": " << corrupt.load() << ",\n";
        oss << "  \"spirv_val_pass\": " << mod_pass.load() << ",\n";
        oss << "  \"spirv_val_fail\": " << mod_fail.load() << ",\n";
        oss << "  \"elapsed_ms\": " << elapsed_ms << ",\n";
        oss << "  \"sample_failures\": [";
        for (size_t i = 0; i < fail_details.size(); ++i) {
            if (i > 0u) oss << ", ";
            oss << JsonEscape(fail_details[i]);
        }
        oss << "]\n}\n";
        std::error_code ec;
        if (json_out_path.has_parent_path()) fs::create_directories(json_out_path.parent_path(), ec);
        const std::string body = oss.str();
        if (!WriteFileAtomic(json_out_path, body.data(), body.size())) {
            std::fprintf(stderr, "shader-sweep: failed to write %s\n", json_out_path.c_str());
            return 1;
        }
    }

    return (corrupt.load() == 0u && mod_fail.load() == 0u) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Fast built-in self-test for CTest (< 0.5 s)
// -----------------------------------------------------------------------------
int RunSelfTest() {
    // 1. FIPS 180-4 SHA-256 test vector
    const std::string abc = Sha256::Hex("abc", 3u);
    if (abc != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
        std::fprintf(stderr, "self-test FAIL: SHA-256('abc') = %s\n", abc.c_str());
        return 1;
    }

    // 2. Synthetic corpus write, dedup, JSON round-trip, real SM86 CS compile + spirv-val
    char tmpl[] = "/tmp/mariachii_sweep_selftest_XXXXXX";
    if (mkdtemp(tmpl) == nullptr) {
        std::fprintf(stderr, "self-test FAIL: mkdtemp\n");
        return 1;
    }
    const fs::path root(tmpl);
    const fs::path corpus = root / "corpus";
    const fs::path blobs = corpus / "blobs";
    std::error_code ec;
    fs::create_directories(blobs, ec);

    // Minimal valid SM86 compute shader: EXIT
    const uint32_t exit_cs[4] = {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u};
    std::vector<uint8_t> code(sizeof(exit_cs));
    std::memcpy(code.data(), exit_cs, sizeof(exit_cs));

    ShaderMeta m{};
    m.stage = "cs";
    m.workgroup_size[0] = 32u;
    m.workgroup_size[1] = 1u;
    m.workgroup_size[2] = 1u;
    m.shared_mem = 0u;
    m.local_mem = 0u;
    m.qmd_major = 2u;
    m.has_tex_cb_slot = true;
    m.tex_cb_slot = 2u;
    m.origin = "selftest_a";

    HarvestStats hs{};
    const std::string h1 = StoreBlobAndMeta(blobs, code, m, &hs);
    m.origin = "selftest_b";
    const std::string h2 = StoreBlobAndMeta(blobs, code, m, &hs);
    if (h1.empty() || h1 != h2 || hs.added != 1u || hs.duplicates != 1u) {
        std::fprintf(stderr, "self-test FAIL: dedup added=%zu dup=%zu\n", hs.added, hs.duplicates);
        fs::remove_all(root, ec);
        return 1;
    }
    if (!WriteCorpusIndex(corpus)) {
        std::fprintf(stderr, "self-test FAIL: WriteCorpusIndex\n");
        fs::remove_all(root, ec);
        return 1;
    }

    const fs::path report = root / "report.json";
    if (RunCorpusSweep(corpus, 1u, false, "all", {}, report, true) != 0) {
        std::fprintf(stderr, "self-test FAIL: RunCorpusSweep failed\n");
        fs::remove_all(root, ec);
        return 1;
    }

    // 3. Baseline regression detection check
    std::unordered_map<std::string, bool> prev_ok;
    if (!LoadBaselineOkMap(report, &prev_ok) || !prev_ok[h1]) {
        std::fprintf(stderr, "self-test FAIL: LoadBaselineOkMap\n");
        fs::remove_all(root, ec);
        return 1;
    }
    BlobResult fail_res{};
    fail_res.hash = h1;
    fail_res.stage = "cs";
    fail_res.compile_ok = false;
    const BaselineDiff reg = ComputeBaselineDiff(prev_ok, {fail_res}, false);
    if (reg.regressions.size() != 1u || reg.regressions[0] != h1) {
        std::fprintf(stderr, "self-test FAIL: regression diff missed %s\n", h1.c_str());
        fs::remove_all(root, ec);
        return 1;
    }

    // 4. Synthetic sw2_spirv_v6.{bin,idx} record validation via Zstd + SPIRV-Tools
    std::vector<uint32_t> spv_words;
    {
        shader::SetHostShaderProfile(64u, true);
        void* raw = mmap(nullptr, kWorkerArenaSize, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) {
            fs::remove_all(root, ec);
            return 1;
        }
        auto* arena = static_cast<uint8_t*>(raw);
        std::memcpy(arena + kSlot0Base, code.data(), code.size());
        shader::ShaderEnvContext env{};
        env.fastmem_base = arena;
        env.workgroup_size[0] = 32u;
        const auto out = shader::CompileSwitch2ComputeToSpirv(arena, kSlot0Base, kSlot0Base, &env);
        munmap(raw, kWorkerArenaSize);
        if (!out.ok || out.spirv.empty()) {
            std::fprintf(stderr, "self-test FAIL: synthetic CS compile: %s\n", out.error);
            fs::remove_all(root, ec);
            return 1;
        }
        spv_words = out.spirv;
    }
    std::vector<uint8_t> payload;
    auto push_u32 = [&](uint32_t v) {
        const size_t pos = payload.size();
        payload.resize(pos + 4u);
        std::memcpy(payload.data() + pos, &v, 4u);
    };
    push_u32(0u); // 0 CachedEnvProbe records
    push_u32(static_cast<uint32_t>(spv_words.size()));
    const size_t ppos = payload.size();
    payload.resize(ppos + spv_words.size() * sizeof(uint32_t));
    std::memcpy(payload.data() + ppos, spv_words.data(), spv_words.size() * sizeof(uint32_t));

    std::vector<uint8_t> comp(ZSTD_compressBound(payload.size()));
    const size_t csz = ZSTD_compress(comp.data(), comp.size(), payload.data(), payload.size(), 1);
    if (ZSTD_isError(csz)) {
        fs::remove_all(root, ec);
        return 1;
    }
    comp.resize(csz);
    const uint64_t csum = ChecksumPayload(comp.data(), comp.size());
    DiskRecHdr rh{kSpirvDiskMagic, kSpirvDiskVersion, 2u, static_cast<uint32_t>(comp.size()), csum, 1ull, 2ull};
    DiskIdxRec ir{2u, rh.payload_bytes, sizeof(DiskRecHdr), csum, 1ull, 2ull};

    const fs::path bin_p = root / "sw2_spirv_v6.bin";
    const fs::path idx_p = root / "sw2_spirv_v6.idx";
    {
        std::ofstream bf(bin_p, std::ios::binary);
        bf.write(reinterpret_cast<const char*>(&rh), sizeof(rh));
        bf.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(comp.size()));
        std::ofstream inf(idx_p, std::ios::binary);
        inf.write(reinterpret_cast<const char*>(&ir), sizeof(ir));
    }
    if (ValidateSpirvCache(bin_p, idx_p, 1u, {}) != 0) {
        std::fprintf(stderr, "self-test FAIL: ValidateSpirvCache failed\n");
        fs::remove_all(root, ec);
        return 1;
    }

    fs::remove_all(root, ec);
    std::printf("shader-sweep self-test: PASS (SHA-256, dedup, SM86 CS compile+spirv-val, baseline diff, cache validate)\n");
    return 0;
}

void PrintUsage() {
    std::printf(
        "Usage:\n"
        "  mariachii-shader-sweep --self-test\n"
        "  mariachii-shader-sweep --harvest-mframe <path.mframe> --corpus <dir> [--origin <tag>]\n"
        "  mariachii-shader-sweep --corpus <dir> [--jobs N] [--vk-compile] [--radv-profile] [--stage all|vs|gs|fs|cs|mesh]\n"
        "                         [--baseline <prev.json>] [--json-out <out.json>] [--strict]\n"
        "  mariachii-shader-sweep --validate-spirv-cache <bin_path> <idx_path> [--jobs N] [--json-out <out.json>]\n");
}

} // namespace

int main(int argc, char** argv) {
    bool self_test = false;
    bool vk_compile = false;
    bool radv_profile = false;
    bool strict = false;
    std::string harvest_mframe;
    std::string corpus_dir;
    std::string origin;
    std::string stage_filter = "all";
    std::string baseline_path;
    std::string json_out_path;
    std::string cache_bin;
    std::string cache_idx;
    uint32_t jobs = 0u;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "shader-sweep: missing argument for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--self-test") {
            self_test = true;
        } else if (arg == "--harvest-mframe") {
            harvest_mframe = need_val("--harvest-mframe");
        } else if (arg == "--corpus") {
            corpus_dir = need_val("--corpus");
        } else if (arg == "--origin") {
            origin = need_val("--origin");
        } else if (arg == "--jobs") {
            jobs = static_cast<uint32_t>(std::strtoul(need_val("--jobs"), nullptr, 10));
        } else if (arg == "--vk-compile") {
            vk_compile = true;
        } else if (arg == "--radv-profile") {
            radv_profile = true;
        } else if (arg == "--stage") {
            stage_filter = need_val("--stage");
        } else if (arg == "--baseline") {
            baseline_path = need_val("--baseline");
        } else if (arg == "--json-out") {
            json_out_path = need_val("--json-out");
        } else if (arg == "--strict") {
            strict = true;
        } else if (arg == "--validate-spirv-cache") {
            cache_bin = need_val("--validate-spirv-cache");
            cache_idx = need_val("--validate-spirv-cache <idx>");
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage();
            return 0;
        } else {
            std::fprintf(stderr, "shader-sweep: unknown option %s\n", arg.c_str());
            PrintUsage();
            return 2;
        }
    }

    if (self_test) return RunSelfTest();

    if (!cache_bin.empty()) {
        return ValidateSpirvCache(cache_bin, cache_idx, jobs, json_out_path);
    }
    if (!harvest_mframe.empty()) {
        if (corpus_dir.empty()) {
            std::fprintf(stderr, "shader-sweep: --harvest-mframe requires --corpus <dir>\n");
            return 2;
        }
        return HarvestMframe(harvest_mframe, corpus_dir, origin);
    }
    if (!corpus_dir.empty()) {
        return RunCorpusSweep(corpus_dir, jobs, vk_compile, stage_filter,
                              baseline_path, json_out_path, strict, radv_profile);
    }
    PrintUsage();
    return 2;
}
