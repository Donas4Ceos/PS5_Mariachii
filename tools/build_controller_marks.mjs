// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
// Rebuild the four input labels on the adapted M3D4 gamepad. No texture edits.
// Model attribution and modification history are in ui/assets/Controllers.txt.
import assert from 'node:assert/strict';
import {readFileSync, writeFileSync} from 'node:fs';
import {constants, zstdCompressSync, zstdDecompressSync} from 'node:zlib';

const source = new URL('../ui/assets/dual.m3d.zst', import.meta.url);
const data = zstdDecompressSync(readFileSync(source));
const u = offset => data.readUInt32LE(offset);
const parts = 80 + 120 * u(12);
const vertices = parts + 176 * u(16);
const indices = vertices + u(4) * 20;
const texture = indices + u(8) * 4;
assert.equal(u(0), 0x3444334d);
assert.equal(u(28), 4);
assert.equal(texture + 1920 * u(20) * 4, data.length);

const lerp = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const side = (a, b, c) => (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0]);

// Convex pieces in millimetres, in the controller's local XY plane.
function strokes(index) {
    function outline(outer, scale, y = 0) {
        const inner = outer.map(p => lerp([0, y], p, scale));
        return outer.map((a, i) => {
            const j = (i + 1) % outer.length;
            return [a, outer[j], inner[j], inner[i]];
        });
    }
    if (index === 0) {
        const bar = (left, right) => [[left,-.25], [right,-.25], [right,.25], [left,.25]];
        const rotate = (path, d) => path.map(([x, y]) => [
            (x - d*y) / Math.SQRT2, (d*x + y) / Math.SQRT2
        ]);
        return [rotate(bar(-3.54, 3.54), 1), rotate(bar(-3.54, -.25), -1), rotate(bar(.25, 3.54), -1)];
    }
    if (index === 1)
        return outline(Array.from({length: 80}, (_, i) => {
            const a = i * 2 * Math.PI / 80;
            return [3.03 * Math.cos(a), 3.03 * Math.sin(a)];
        }), 2.57 / 3.03);
    if (index === 2)
        return outline([[-2.65,-2.65], [2.65,-2.65], [2.65,2.65], [-2.65,2.65]], 2.20 / 2.65);
    return outline([[-3.38,-2.48], [3.38,-2.48], [0,3.20]], .766, -.56);
}

// Clip the existing dome triangles to each stroke. Interpolate depth, normal
// and local shading at every cut so a mark stays flush even on a tilted cap.
function clip(poly, path) {
    let a = path.at(-1);
    for (const b of path) {
        if (!poly.length) break;
        const next = [];
        let p = poly.at(-1), d = side(a, b, p);
        for (const q of poly) {
            const e = side(a, b, q);
            if ((d < 0) !== (e < 0)) next.push(lerp(p, q, d / (d - e)));
            if (e >= 0) next.push(q);
            p = q;
            d = e;
        }
        poly = next;
        a = b;
    }
    return poly;
}

function label(joint, cap) {
    const points = cap.points.map(buf => {
        const v = Array.from({length: 8}, (_, i) => buf.readInt16LE(2 * i));
        return [v[0]/300, v[1]/300, ...v.slice(2)];
    });
    const centre = [0, 1].map(i => {
        const all = points.map(p => p[i]);
        return (Math.min(...all) + Math.max(...all)) * .5;
    });
    const paths = strokes(joint).map(path => path.map(p => p.map((x,i) => x + centre[i])));
    const out = {points: [], ids: []};
    const seen = new Map();
    function emit(v) {
        const raw = Buffer.alloc(20);
        v.forEach((x, i) => raw.writeInt16LE(Math.round(i < 2 ? x * 300 : i === 2 ? x + 5 : x), 2*i));
        const key = raw.toString('hex');
        if (!seen.has(key)) seen.set(key, out.points.push(raw) - 1);
        return seen.get(key);
    }
    for (let i = 0; i < cap.ids.length; i += 3) {
        const tri = cap.ids.slice(i, i + 3).map(id => points[id]);
        if (tri.some(p => p[6] < 16384)) continue;
        for (const path of paths) {
            const poly = clip(tri, path);
            for (let j = 2; j < poly.length; ++j) {
                if (Math.abs(side(poly[0], poly[j-1], poly[j])) < .00001) continue;
                const ids = [poly[0], poly[j-1], poly[j]].map(emit);
                if (new Set(ids).size === 3) out.ids.push(...ids);
            }
        }
    }
    assert(out.ids.length > 0);
    return out;
}

const header = Buffer.from(data.subarray(0, vertices));
const blocks = [], triangles = [];
let count = 0, first = 0, previous;
for (let i = 0; i < u(16); ++i) {
    const part = parts + 176 * i;
    const joint = data.readInt32LE(part + 8);
    let mesh;
    if (i < 16 && i % 4 === 3) {
        assert.equal(joint, i >> 2);
        assert.equal(data.readInt32LE(part - 176 + 8), joint);
        assert.equal(data.readInt32LE(part + 16), -1);
        mesh = label(joint, previous);
    } else {
        const ids = Array.from({length: u(part + 4)}, (_, k) => u(indices + 4 * (u(part) + k)));
        const start = ids.reduce((a, b) => Math.min(a, b));
        const end = 1 + ids.reduce((a, b) => Math.max(a, b));
        assert(end <= u(4));
        const points = Array.from({length: end-start}, (_, j) => {
            const off = vertices + 20 * (start + j);
            return data.subarray(off, off + 20);
        });
        mesh = {points, ids: ids.map(id => id - start)};
    }
    const block = Buffer.alloc(4 * mesh.ids.length);
    mesh.ids.forEach((v, k) => block.writeUInt32LE(count + v, 4*k));
    triangles.push(block);
    blocks.push(Buffer.concat(mesh.points));
    header.writeUInt32LE(first, part);
    header.writeUInt32LE(mesh.ids.length, part + 4);
    count += mesh.points.length;
    first += mesh.ids.length;
    previous = mesh;
}
header.writeUInt32LE(count, 4);
header.writeUInt32LE(first, 8);
const modified = Buffer.concat([header, ...blocks, ...triangles, data.subarray(texture)]);
if (process.argv[2] === '--write') {
    writeFileSync(source, zstdCompressSync(modified, {params: {
        [constants.ZSTD_c_compressionLevel]: 14, [constants.ZSTD_c_checksumFlag]: 1
    }}));
} else {
    assert(modified.equals(data), 'Regenerate the gamepad labels with --write');
}
console.log('Gamepad labels verified for all four face buttons.');
