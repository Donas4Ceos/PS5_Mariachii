// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/menu_jobs.h"
#include "ui/artwork.h"
#include "ui/memories.h"
#include "loader/nup_archive.h"

namespace mariachii::ui {

MenuJobs::~MenuJobs() {
    stop_.store(true);
    if (action_ != Action::None) pthread_join(thread_, nullptr);
}

bool MenuJobs::Start(Work work) {
    if (action_ != Action::None || work.action == Action::None) return false;
    work_ = std::move(work);
    reply_ = {};
    reply_.action = work_.action;
    done_.store(false);
    stop_.store(false);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2u << 20);
    const int status = pthread_create(&thread_, &attr, [](void* p) -> void* {
        auto& task = *static_cast<MenuJobs*>(p);
        task.Run();
        task.done_.store(true, std::memory_order_release);
        return nullptr;
    }, this);
    pthread_attr_destroy(&attr);
    if (status) return false;
    action_ = work_.action;
    return true;
}

void MenuJobs::CancelImage() {
    if (action_ == Action::Image) stop_.store(true);
}

bool MenuJobs::Poll(Reply& reply) {
    if (action_ == Action::None || !done_.load(std::memory_order_acquire)) return false;
    pthread_join(thread_, nullptr);
    action_ = Action::None;
    reply = std::move(reply_);
    return true;
}

void MenuJobs::Run() {
    using Result = SaveStore::Result;
    if (work_.action == Action::ClearArtwork) {
        reply_.result = ArtworkService::ClearCache(work_.directory) ? Result::Ok : Result::IoError;
        return;
    }
    if (work_.action == Action::Image) {
        reply_.image = ArtworkService::Variant(work_.directory, work_.input, work_.download, stop_);
        reply_.result = reply_.image.empty() ? Result::Invalid : Result::Ok;
        return;
    }
    if (work_.action == Action::Card) {
        reply_.result = Memories::Export(work_.input, work_.mounts);
        return;
    }
    // The catalog ID may identify a base title while the loader selects
    // another embedded program. Use the exact boot decision for save access.
    reply_.program = work_.program;
    if (!work_.archive.empty()) {
        loader::NupArchive package;
        if (!package.Open(work_.archive.c_str())) {
            reply_.program = 0;
            return;
        }
        reply_.program = package.Selected().program_id;
    }
    if (!reply_.program) return;
    SaveStore saves(work_.profile, reply_.program, work_.mounts);
    switch (work_.action) {
        case Action::Automatic:
            reply_.result = saves.Backup(SaveStore::Kind::Automatic);
            return;
        case Action::Backup: reply_.result = saves.Backup(SaveStore::Kind::Manual, work_.input); break;
        case Action::Recycle: reply_.result = saves.Recycle(); break;
        case Action::Restore: reply_.result = saves.Restore(work_.snapshot); break;
        case Action::Export: reply_.result = saves.Export(); break;
        default: break;
    }
    auto status = saves.Inspect(reply_.timeline);
    if (work_.action == Action::Inspect) reply_.result = status;
}

} // namespace mariachii::ui
