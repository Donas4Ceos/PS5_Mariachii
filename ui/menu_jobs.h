// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include "ui/save_store.h"
#include <atomic>
#include <pthread.h>

namespace mariachii::ui {

// One operation at a time. No pointers to live menu, settings or library objects
// cross the thread boundary. The menu joins before it can launch a game.
class MenuJobs {
public:
    enum class Action { None, Inspect, Backup, Restore, Recycle, Export, Image, Card, Automatic, ClearArtwork };
    struct Work {
        Action action = Action::None;
        std::string profile, directory, input, archive;
        uint64_t program = 0;
        bool download = false;
        SaveStore::Snapshot snapshot;
        std::string mounts = "/mnt";
    };
    struct Reply {
        Action action = Action::None;
        SaveStore::Result result = SaveStore::Result::IoError;
        SaveStore::Timeline timeline;
        uint64_t program = 0;
        std::string image;
    };
    MenuJobs() = default;
    ~MenuJobs();
    MenuJobs(const MenuJobs&) = delete;
    MenuJobs& operator=(const MenuJobs&) = delete;
    bool Start(Work work);
    Action Current() const { return action_; }
    bool Poll(Reply& reply);
    void CancelImage();

private:
    void Run();
    Action action_ = Action::None;
    Work work_;
    Reply reply_;
    pthread_t thread_{};
    std::atomic<bool> done_{false}, stop_{false};
};

} // namespace mariachii::ui
