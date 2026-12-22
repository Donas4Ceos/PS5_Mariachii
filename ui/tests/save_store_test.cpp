// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "ui/save_store.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <minizip/zip.h>
#include <unistd.h>

namespace {
using Store = mariachii::ui::SaveStore;
using Kind = Store::Kind;
using Result = Store::Result;
namespace fs = std::filesystem;

void Check(bool value, const char* message) {
    if (!value) {
        std::fprintf(stderr, "save test failed: %s\n", message);
        std::exit(1);
    }
}

std::string Read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

void Put(const std::string& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    Check(out.good(), "write test fixture");
}

void Fixture(const std::string& name, const std::string& member, Kind kind = Kind::Portable, std::time_t stamp = 100) {
    auto f = zipOpen64(name.c_str(), APPEND_STATUS_CREATE);
    Check(f, "open fixture");
    const std::string header = "Mariachii 1 000000000000002A " + std::to_string(unsigned(kind)) + " " +
        std::to_string(stamp) + " 1 1\n\n";
    for (auto& [entry, data] : std::vector<std::pair<std::string, std::string>>{
        {"Mariachii.txt", header}, {member, "a"}}) {
        Check(zipOpenNewFileInZip(f, entry.c_str(), nullptr, nullptr, 0, nullptr, 0, nullptr, 0, 0) == ZIP_OK &&
              zipWriteInFileInZip(f, data.data(), unsigned(data.size())) == ZIP_OK &&
              zipCloseFileInZip(f) == ZIP_OK, "write fixture");
    }
    Check(zipClose(f, nullptr) == ZIP_OK, "finish fixture");
}
}

int main() {
    char temp[] = "/tmp/mariachii-saves-XXXXXX";
    Check(::mkdtemp(temp), "create private root");
    const std::string root(temp), mounts = root + "/mnt";
    Store a(root, 42, mounts);
    const auto& live = a.LivePath();
    const auto file = live + "/f/data";
    Store::Timeline list;
    Check(a.Inspect(list) == Result::Ok && !list.files && list.copies.empty(), "fresh timeline");
    Check(a.Export() == Result::NoUsb, "no mounted drive");
    Check(a.Backup(Kind::Manual, "nothing") == Result::Empty, "no empty backups");
    fs::create_directories(live + "/f/empty");
    std::string data(400000, 'x');
    data[100] = '\0';
    Put(file, data);
    Put(live + "/.hidden", "");
    Check(a.Backup(Kind::Manual, "My save") == Result::Ok, "zip with subfolders and binary data");
    Check(a.Inspect(list) == Result::Ok && list.files == 2 && list.bytes == data.size() &&
          list.copies.size() == 1 && list.copies[0].label == "My save", "inspect");
    const auto named = list.copies.at(0);
    Put(file, "newer");
    Check(a.Restore(named) == Result::Ok && Read(file) == data && fs::is_directory(live + "/f/empty"),
          "restore complete tree");
    Check(a.Inspect(list) == Result::Ok && list.copies.at(0).kind == Kind::Previous, "restore safety copy");
    Check(a.Restore(list.copies.at(0)) == Result::Ok && Read(file) == "newer", "undo restore");
    for (int i = 0; i < 7; ++i) Check(a.Backup(Kind::Automatic) == Result::Ok, "automatic copy");
    Check(a.Inspect(list) == Result::Ok && list.copies.size() == Store::kAutomaticCopies + 3 &&
          list.copies.back().file == named.file, "rotation protects named and undo copies");
    Check(a.Recycle() == Result::Ok && !fs::exists(live), "recycle current data");
    Check(a.Inspect(list) == Result::Ok && !list.files && list.copies.front().kind == Kind::Recycled,
          "recycle entry available");
    Check(a.Restore(list.copies.front()) == Result::Ok && Read(file) == "newer", "recover recycled save");
    fs::create_directories(mounts + "/usb3");
    Check(a.Export() == Result::Ok && a.Inspect(list) == Result::Ok, "export to mounted USB");
    const auto usbit = std::find_if(list.copies.begin(), list.copies.end(), [](auto& item) { return item.usb == 3; });
    Check(usbit != list.copies.end(), "USB export visible");
    auto usb = *usbit;
    fs::create_directories(root + "/second");
    Store b(root + "/second", 42, mounts);
    Check(b.Restore(usb) == Result::Ok && Read(b.LivePath() + "/f/data") == "newer", "USB into second profile");
    Put(b.LivePath() + "/f/data", "separate");
    Check(Read(file) == "newer", "profile isolation");
    const std::string disk = mounts + "/usb3/mariachii/saves/";
    const std::string path = disk + "000000000000002A/" + usb.file;
    const auto other = disk + "000000000000002B/";
    fs::create_directories(other);
    fs::copy_file(path, other + usb.file);
    Check(Store(root, 43, mounts).Restore(usb) == Result::Invalid, "reject wrong game");
    const auto local = root + "/backups/000000000000002A/";
    auto aged = [&](const std::string& folder, Kind kind, int days) {
        const auto stamp = std::time(nullptr) - days * 86400;
        char name[40]{};
        std::snprintf(name, sizeof(name), "m-%012lld%06u.zip", static_cast<long long>(stamp), unsigned(kind));
        Fixture(folder + name, "save/slot", kind, stamp);
        return folder + name;
    };
    const auto old = aged(local, Kind::Recycled, Store::kRecycleDays + 1);
    const auto recent = aged(local, Kind::Recycled, Store::kRecycleDays - 1);
    const auto manual = aged(local, Kind::Manual, Store::kRecycleDays + 1);
    const auto external = aged(disk + "000000000000002A/", Kind::Recycled, Store::kRecycleDays + 1);
    Check(a.Inspect(list) == Result::Ok && !fs::exists(old) && fs::exists(recent) &&
          fs::exists(manual) && fs::exists(external), "only expire local recycled copies beyond 30 days");
    fs::resize_file(path, 14);
    Check(a.Restore(usb) == Result::Invalid && Read(file) == "newer", "truncated USB");
    for (auto& member : {"save/../escape", "save//absolute", "save/./x", "save/a\\b", "save/a/../../b"}) {
        Fixture(path, member);
        usb.size = fs::file_size(path);
        usb.created = 100;
        Check(a.Restore(usb) == Result::Invalid && !fs::exists(root + "/save/escape") &&
              Read(file) == "newer", "path outside staging rejected");
    }
    fs::create_symlink(file, live + "/link");
    Check(a.Recycle() == Result::IoError && Read(file) == "newer", "refuse linked content");
    fs::remove(live + "/link");
    fs::rename(live, live + ".previous");
    fs::create_directories(live + ".incoming");
    Put(live + ".incoming/incomplete", "interrupted");
    Check(a.Recover() == Result::Recovered && Read(file) == "newer" && !fs::exists(live + ".incoming"),
          "recover interrupted restore");
    fs::create_directories(live + ".previous");
    Put(live + ".previous/pre-restore", "older");
    Check(a.Recover() == Result::Ok && Read(file) == "newer" && !fs::exists(live + ".previous"),
          "interruption after new data was installed keeps the completed restore");
    fs::remove_all(root);
    std::puts("Save storage tests passed");
}
