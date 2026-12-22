// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Theme artwork uses the same batched primitives as the rest of Home.
void MenuPainter::Bunting(float start, float end, float y, float drop, float span) {
    constexpr Color dyes[]{H(0xe7415c), H(0x009889), H(0xffa32d), H(0xdb287d), H(0x6551c0)};
    const int n = std::max(1, int((end - start) / span));
    const float w = (end - start) / n;
    const auto line = [&](float u) { return y + drop * 4 * (1 - u) * u; };
    for (int i = 0; i < n; ++i) {
        const float x = start + i * w, l = line(float(i) / n), b = line(float(i + 1) / n);
        const float h = w * (.62f + .023f * std::sin(m.now_ * 1.7f + i * .95f));
        r.DrawLine(x, l, x + w, b, 2.4f, muted.WithAlpha(.62f));
        const Color color = dyes[i % 5];
        const float cx = x + w * .5f, top = (l + b) * .5f, d = w * .125f;
        r.DrawRect(x + .09f * w, top, w * .82f, h, d * .42f, color);
        for (int j = -2; j <= 2; ++j) Circle(cx + j * .153f * w, top + h, w * .15f, color);
        for (int j = 0; j < 6; ++j) {
            const float a = 1.0472f * j;
            Circle(cx + d * 1.48f * std::sin(a), top + h * .53f + d * 1.48f * std::cos(a),
                   d * .78f, white.WithAlpha(.80f));
        }
        Circle(cx, top + h * .53f, d * 1.16f, white.WithAlpha(.98f));
    }
}

void MenuPainter::ThemeDecor(bool home) {
    const unsigned theme = c.Theme();
    if (theme == 6 || c.high_contrast) return;
    const int month = m.today_.month, day = m.today_.day;
    const bool fiesta = (month == 9 && (day == 15 || day == 16)) || (month == 5 && day == 5);
    const bool flowers = month == 11 && day <= 2;
    const bool christmas = m.calendar_.Christmas(m.today_);
    const bool snow = christmas || (month == 12 && day >= 21) || (month == 1 && day <= 5);
    if (christmas) {
        constexpr Color bulbs[]{H(0xfa395d), H(0xffbc38), H(0x00c99b), H(0x50aeff)};
        const auto wire = [](float u) { return 18 - 39 * u * u; };
        for (int side = 0; side < 2; ++side) {
            const float edge = side ? 1920 : 0, dir = side ? -1 : 1;
            for (int i = 0; i < 12; ++i) {
                const float x = edge + dir * (i * 40 + 17);
                const float y = wire(i / 11.f), length = i % 2 ? 12 : 19;
                r.DrawLine(x - dir * 20, wire((i - .5f) / 11), x + dir * 20, wire((i + .5f) / 11),
                           3, H(0x164d49, .88f));
                r.DrawRect(x - 1, y, 2, length, 1, H(0x164d49));
                r.DrawRect(x - 4, y + length - 4, 8, 7, 2, H(0x164d49));
                const auto color = bulbs[(i + side) % 4];
                const float pulse = .7f + .22f * std::sin(m.now_ * 1.65f + i * 1.8f);
                r.DrawShadow(x - 7, y + length, 14, 15, 7, color.WithAlpha(pulse * .65f), 15);
                Circle(x, y + length + 7, 14, color);
                Circle(x - 2, y + length + 5, 5, white.WithAlpha(pulse));
            }
        }
        // Keep snow away from the action bar and the game shelf.
        for (int i = 0; i < 48; ++i) {
            const float drift = std::fmod(i * .618f + (.026f + .012f * (i % 3)) * m.now_, 1.f);
            const float x = 25 + i * 739 % 1868 + 17 * std::sin(.57f * m.now_ + i);
            if (t && x > 75 && x < 760) continue;
            const float y = 130 + (home ? 514.f : 139.f) * drift;
            const auto a = .75f * std::sin(drift * 3.14159f);
            Circle(x, y, 8 + 2 * (i % 3), H(0x8dcff9, .35f * a));
            Circle(x, y, 4 + i % 3, white.WithAlpha(a));
        }
    } else if (theme == 5 || fiesta) {
        Bunting(-25, 488, -34, 36, 56);
        Bunting(1432, 1945, -34, 36, 56);
        for (int i = 0; i < 52; ++i) {
            const float y = 1077 + (i % 4 == 2 ? -3 : 0);
            r.DrawPetal(10 + i * 37, y, 20, .785f * (i % 2 ? 1 : -1),
                        (i % 3 ? primary : H(0x048682)).WithAlpha(.74f), false);
        }
    } else if (theme == 3) {
        if (home) {
            r.DrawGradientRect(0, 0, 1920, 383, 0, base.WithAlpha(.36f), base.WithAlpha(0));
            Icon(Moon, 761, 192, 77, primary, -.19f);
            Icon(Sparkle, 803, 161, 21, primary.WithAlpha(.9f));
        }
        for (int i = 0; i < 40; ++i) {
            const float px = 14 + (i * 211 % 1890);
            const float py = 16 + (i * 97 % (home ? 550 : 194));
            if ((py < 128 && px > 76 && px < 1844) || (px < 655 && px > 70) || (px > 890 && px < 1800)) continue;
            const float v = .57f + .27f * std::sin(m.now_ * 1.48f + i);
            if (i % 3) Circle(px, py, 3 + i % 5, primary.WithAlpha(v));
            else Icon(Sparkle, px, py, 14 + i % 10, primary.WithAlpha(v));
        }
    } else if (theme == 2) {
        // Terracotta sun and woven trim.
        if (home) {
            const float x = 60, y = 611;
            for (int i = 0; i < 32; ++i) {
                const float a = i * .19635f + .022f * m.now_;
                r.DrawLine(x + std::cos(a) * 59, y + std::sin(a) * 59,
                           x + std::cos(a) * (i % 2 ? 86 : 109), y + std::sin(a) * (i % 2 ? 86 : 109),
                           4, primary.WithAlpha(.16f));
            }
            Circle(x, y, 97, secondary.WithAlpha(.25f));
        }
        for (int i = 0; i < 60; ++i)
            r.DrawLine(i * 32, i % 2 ? 1079 : 1067, i * 32 + 32, i % 2 ? 1067 : 1079,
                       4, primary.WithAlpha(.42f));
    }
    if (theme == 4 || flowers) {
        const Color leaf = flowers ? H(0xc05631) : H(0x117350), bud = flowers ? H(0xff9822) : primary;
        r.DrawGardenEdges(m.now_, 143, 18, leaf, bud, gold);
    }
    if (snow) {
        for (int i = 0; i < 31; ++i) {
            const float y = 138 + std::fmod(31 * i + 11 * m.now_, 807.f);
            const float x = (i % 2 ? 1874 : 43) + std::sin(m.now_ * .65f + i) * 24;
            Icon(Sparkle, x, y, 10 + i % 18, (dark ? white : accent).WithAlpha(.40f), i + m.now_ * .22f);
        }
    }
}

void MenuPainter::ThemePanel() {
    Panel(283, 126, 1354, 828, words.theme);
    for (int i = 0; i < m.RowCount(); ++i) {
        const bool chosen = i == m.row_;
        const float x = 340 + (i % 4) * 317, y = 257 + (i / 4) * 277;
        const auto& p = kPalettes[i];
        const auto a = H(p.primary), b = H(p.secondary);
        r.DrawShadow(x, y + 8, 288, 244, 24, H(0x0b1534, .14f), 15);
        r.DrawRect(x, y, 288, 244, 24, H(p.paper), H(p.ink, .12f), 1);
        r.DrawGradientRect(x + 11, y + 11, 266, 157, 16, H(p.base),
                           Blend(H(p.base), b, i == 6 ? 0.f : .22f), 2);
        if (i == 3 || i == 1) Icon(Moon, x + 216, y + 64, 60, b, -.19f);
        else Circle(x + 216, y + 64, 60, b);
        if (i == 5) Bunting(x + 16, x + 272, y + 21, 21, 36);
        if (i == 4) {
            for (int j = 0; j < 9; ++j)
                r.DrawPetal(x + 142 + j * 14, y + 123 + (j % 2) * 15, 57, j * 1.4f,
                            (j % 3 ? b : a).WithAlpha(.8f), true);
        }
        if (i == 3 || i == 6)
            for (int j = 0; j < 6; ++j) Icon(Sparkle, x + 93 + j * 23, y + 30 + (j * 57) % 79, 15, a);
        Icon(Hat, x + 62, y + 83, 53, H(p.ink));
        r.DrawRect(x + 43, y + 124, 89, 24, 12, H(p.button));
        Circle(x + 150, y + 136, 23, a);
        Text(x + 25, y + 204, ThemeName(i, words), 24, H(p.ink), true, Left, 237);
        if (chosen) Ring(x, y, 288, 244, 24);
    }
    Text(1435, 604, words.preview_art, 20, muted, true, Center, 249);
    for (int j = 0; j < 3; ++j) Circle(1373 + j * 62, 664, 50, j == 0 ? primary : j == 1 ? secondary : accent);
    Text(1435, 727, ThemeName(c.Theme(), words), 25, ink, true, Center, 264);
    const float right = Hint(1579, 882, UiIcon::Circle, words.cancel);
    const float stop = Hint(right, 882, UiIcon::Cross, words.select);
    Credits(336, 882, stop - 336);
}

void MenuPainter::Prize(unsigned number, float x, float y, float size) {
    if (!number || number > Memories::kGoals.size() || m.rewards_ < 0) {
        Portrait(c.avatar, x, y, size, false);
        return;
    }
    const float u = (number - 1) % 3 / 3.f, v = (number - 1) / 3 * .5f;
    r.DrawRegion(m.rewards_, x - size * .5f, y - size * .5f, size, size, size * .5f,
                 u + .002f, v + .002f, u + 1.f / 3.f - .002f, v + .498f);
}

void MenuPainter::Frame(float x, float y, float size) {
    if (c.frame) {
        const Color a = c.frame == 1 ? H(0x00b38d) : c.frame == 2 ? H(0xfc466e) : H(0xf8b112);
        r.DrawRect(x - size * .5f - 4, y - size * .5f - 4, size + 8, size + 8, size * .5f + 4, clear, a, 4);
        for (unsigned i = 0; i < 2 + c.frame; ++i) {
            const float angle = m.now_ * .73f + i * 6.28318f / (2 + c.frame);
            const float d = size * .5f + 3;
            const float xx = x + std::sin(angle) * d, yy = y + std::cos(angle) * d;
            if (c.frame == 1) Circle(xx, yy, 8, white);
            else Icon(Sparkle, xx, yy, 16 + 6 * std::sin(angle * 3), i % 2 ? white : a, angle);
        }
    }
    if (c.hat) {
        constexpr Color hats[]{H(0xc25076), H(0x137358), H(0xe17514), H(0xb8273b)};
        const float xx = x + size * .27f, yy = y - size * .399f;
        Icon(Hat, xx, yy, size * .615f, white, .36f);
        Icon(Hat, xx, yy, size * .54f, hats[(c.hat - 1) % 4], .36f);
        if (c.hat == 4) Circle(xx + size * .04f, yy - .19f * size, size * .115f, white);
        else Icon(c.hat == 1 ? Sparkle : c.hat == 2 ? Sun : Star, xx, yy - 1, size * .156f, gold);
    }
}
