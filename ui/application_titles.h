// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace mariachii::ui {

// Public descriptions are a fallback for incomplete application metadata.
// Only the table is fetched. The IDs in the library stay on this machine.
class ApplicationTitles {
public:
    static constexpr size_t kIndexLimit = 8u << 20;
    static constexpr size_t kDownloadLimit = 2u << 20;
    static bool ParseId(std::string_view text, uint64_t& id);
    static bool ValidName(std::string_view text);
    bool Import(const std::string& path);
    bool Load(const std::string& path);
    bool Save(const std::string& path) const;
    const std::string* Find(uint64_t program_id) const;
    // Only the platform-specific public list can identify editions by their parent.
    const std::string* FindApplication(uint64_t program_id) const;
    size_t Size() const { return names_.size(); }

private:
    std::unordered_map<uint64_t, std::string> names_;
};
} // namespace mariachii::ui
