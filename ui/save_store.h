// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstdint>
#include <ctime>
#include <string>
#include <vector>

namespace mariachii::ui {

// Only the launcher and the final, quiescent session teardown may touch this store.
class SaveStore {
public:
    enum class Kind { Automatic, Manual, Previous, Recycled, Portable };
    enum class Result { Ok, Empty, NoUsb, Invalid, IoError, Recovered };
    struct Snapshot {
        std::string file, label;
        Kind kind = Kind::Manual;
        std::time_t created = 0;
        uint64_t size = 0;
        int usb = -1;
    };
    struct Timeline {
        std::time_t modified = 0;
        uint64_t bytes = 0;
        unsigned files = 0;
        std::vector<Snapshot> copies;
        bool usb = false;
    };
    static constexpr unsigned kAutomaticCopies = 5;
    static constexpr int kRecycleDays = 30;
    explicit SaveStore(std::string profile, uint64_t program, std::string mounts = "/mnt");
    const std::string& LivePath() const { return live_; }
    Result Recover() const;
    Result Inspect(Timeline& result) const;
    Result Backup(Kind kind, const std::string& label = {}) const;
    Result Restore(const Snapshot& copy) const;
    Result Recycle() const;
    Result Export() const;
    static std::string UsbRoot(const std::string& mounts = "/mnt");

private:
    bool MakeLocal() const;
    bool List(const std::string& dir, int usb, Timeline& result) const;
    Result Write(const std::string& dir, Kind kind, const std::string& label) const;
    std::string UsbDir(int n) const;
    const std::string profile_, mounts_, key_, local_, live_, stage_, previous_, discarded_;
    const uint64_t program_;
};

} // namespace mariachii::ui
