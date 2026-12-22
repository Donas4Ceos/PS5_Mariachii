// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ui/interface_language.h"

#include <array>
#include <cstdint>

namespace mariachii::ui {

struct AvatarGroup {
    const char* sheet;
    const char* InterfaceText::*label;
};

// The saved ID is a row-major cell across these sheets. Append new groups
// so existing profiles keep the same portrait.
inline constexpr std::array kAvatarGroups{
    AvatarGroup{"portraits.png", &InterfaceText::avatars_animals},
    AvatarGroup{"portraits-fiesta.png", &InterfaceText::avatars_fiesta},
    AvatarGroup{"portraits-legends.png", &InterfaceText::avatars_legends},
    AvatarGroup{"portraits-snacks.png", &InterfaceText::avatars_snacks},
    AvatarGroup{"portraits-space.png", &InterfaceText::avatars_space},
};
inline constexpr uint32_t kAvatarColumns = 6;
inline constexpr uint32_t kAvatarRows = 4;
inline constexpr uint32_t kAvatarsPerGroup = kAvatarColumns * kAvatarRows;
inline constexpr uint32_t kAvatarCount = kAvatarGroups.size() * kAvatarsPerGroup;

// IDs 0..119 and their expression data belong to the original sheets.
// Keep the unused cells of Friends reserved so calendar changes never remap an ID.
inline constexpr uint32_t kFriendsFirst = kAvatarCount;
inline constexpr uint32_t kArkSama = kFriendsFirst;
inline constexpr uint32_t kBushigan = kFriendsFirst + 1;
struct FriendPortrait {
    const char* name;
    const char* file;
    uint32_t color;
    unsigned first_revision;
    const char* InterfaceText::*pet_label = nullptr;
};

// Friends are append-only. Their position here is the saved cell in the sixth collection.
inline constexpr std::array kFriendsList{
    FriendPortrait{"ArkSama", "arksama.png", 0x086879, 1},
    FriendPortrait{"Bushigan", "bushigan.png", 0x653890, 2},
    FriendPortrait{"Akex", "akex.png", 0x36664c, 3},
    FriendPortrait{"NewRival", "newrival.png", 0x234da0, 3},
    FriendPortrait{"Kenshin", "kenshin.png", 0xa74842, 3},
    FriendPortrait{"BlackBear", "blackbear.png", 0x895126, 3},
    FriendPortrait{"Hyndrid", "hyndrid.png", 0x036370, 3},
    FriendPortrait{"BestPig", "bestpig.png", 0xa24d75, 4},
    FriendPortrait{"Lestat", "lestat.png", 0xac5324, 5},
    FriendPortrait{"Vampinity", "vampinity.png", 0x075a85, 6},
    FriendPortrait{"Heyde", "heyde.png", 0x284c8f, 7},
    FriendPortrait{"TheNextBigThing", "thenextbigthing.png", 0x9b4e2a, 8},
    FriendPortrait{"Softstar", "softstar.png", 0x02745c, 8},
    FriendPortrait{"Guppy", "guppy.png", 0x324d98, 9, &InterfaceText::mihawks_cat},
    FriendPortrait{"Byte_Down", "byte_down.png", 0xb85436, 11},
};
static_assert(kFriendsList.size() <= kAvatarsPerGroup);
inline constexpr uint32_t kChristmasFirst = kFriendsFirst + kAvatarsPerGroup;
inline constexpr uint32_t kPermanentGroups = kAvatarGroups.size() + 1;
inline constexpr uint32_t kMaxAvatarGroups = kPermanentGroups + 1;

constexpr bool FriendAvatar(uint32_t index) {
    return index >= kFriendsFirst && index < kFriendsFirst + kFriendsList.size();
}

constexpr bool ChristmasAvatar(uint32_t index) {
    return index >= kChristmasFirst && index < kChristmasFirst + kAvatarsPerGroup;
}

constexpr uint32_t SafeAvatar(uint32_t index) {
    return index < kAvatarCount || FriendAvatar(index) || ChristmasAvatar(index) ? index : 0;
}

} // namespace mariachii::ui
