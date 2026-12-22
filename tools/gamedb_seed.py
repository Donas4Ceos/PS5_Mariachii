#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Build or verify the offline GameDB seed. No local library or cache inputs."""
import argparse
import hashlib
import json
import re
import struct
import sys
import unicodedata
import urllib.parse
import urllib.request
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "ui/assets/gamedb.cc0"
MAGIC = b"MGDBCC02"
MAX_BYTES = 8 << 20
# Release builds use the reviewed snapshot, including when completely offline.
APPROVED_SHA256 = "f8b639d0d58292ac178c5626937d2dc581160a2a57daeb1ddcb90929d64bc131"
LANGUAGES = ("en", "en-gb", "ja", "fr", "de", "es-419", "es", "it", "nl",
             "fr-ca", "pt", "ru", "ko", "zh-hant", "zh-hans", "pt-br", "pl", "th",
             "tr", "uk", "cs", "hu", "sv", "mul")
ALIASES = {"en-us": "en", "es-mx": "es-419", "zh-cn": "zh-hans", "zh": "zh-hans", "zh-tw": "zh-hant"}
VALID_ID = re.compile(r"0[14]00[0-9A-F]{12}")
PLATFORM_KEY = re.compile(r"Q[0-9]{15}")
ENDPOINT = "https://query.wikidata.org/sparql"


def fetch_labels(*, platform=False):
    langs = ",".join(f"'{tag}'" for tag in (*LANGUAGES, *ALIASES))
    query = """SELECT ?game ?name WHERE {
      ?game wdt:P400 wd:Q122761124 ; rdfs:label ?name .
      FILTER(LANG(?name) IN (%s))
    }""" % langs if platform else """SELECT ?game ?id ?name WHERE {
      ?game wdt:P11072 ?id ; rdfs:label ?name .
      FILTER(LANG(?name) IN (%s))
    }""" % langs
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(url, headers={
        "Accept": "application/sparql-results+json",
        "User-Agent": "MariachiiGameDB/1.0 (offline CC0 title index; https://github.com/mihawk-99)",
    })
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.geturl() != url or response.status != 200:
            raise ValueError("Unexpected query response")
        data = response.read((32 << 20) + 1)
    if len(data) > 32 << 20:
        raise ValueError("Title response exceeds the size limit")
    return json.loads(data)["results"]["bindings"]


def build(rows, platform_rows=()):
    owners = defaultdict(set)
    labels = defaultdict(dict)

    def take(row, platform):
        match = re.fullmatch(r"https?://www\.wikidata\.org/entity/Q([1-9][0-9]{0,14})", row["game"]["value"])
        if not match:
            return
        owner = match[1]
        if platform:
            # Distinct namespace. These are work labels, never application IDs.
            key = "Q" + owner.zfill(15)
        else:
            key = row["id"]["value"].upper()
            if not VALID_ID.fullmatch(key):
                return
        owners[key].add(owner)
        label = row["name"]
        lang = label.get("xml:lang", "").lower()
        name = unicodedata.normalize("NFC", " ".join(label["value"].split()))
        if not name or len(name.encode()) > 512 or any(
            unicodedata.category(c) in ("Cc", "Cf", "Cs") or c in "<>[]{}|" for c in name
        ):
            return
        target = ALIASES.get(lang, lang)
        if target not in LANGUAGES:
            return
        # Prefer an exact language label to a regional alias. Skip conflicts.
        labels[key, target].setdefault(lang, set()).add(name)

    for row in rows:
        take(row, False)
    for row in platform_rows:
        take(row, True)
    lines = []
    for (key, lang), variants in sorted(labels.items()):
        if len(owners[key]) != 1:
            continue
        candidates = variants.get(lang) or set.union(*variants.values())
        if len(candidates) == 1:
            lines.append(f"{key}\t{lang}\t{next(iter(candidates))}\n")
    text = "".join(lines).encode()
    if not text or len(text) > MAX_BYTES:
        raise ValueError("Empty or oversized seed")
    return MAGIC + struct.pack("<I", len(text)) + zlib.compress(text, 9)


def check(data, *, approved=True):
    if approved and hashlib.sha256(data).hexdigest() != APPROVED_SHA256:
        raise ValueError("Unexpected GameDB data. Only the reviewed CC0 snapshot can ship.")
    if not data.startswith(MAGIC) or not 12 < len(data) <= MAX_BYTES:
        raise ValueError("Invalid GameDB header")
    size, = struct.unpack_from("<I", data, len(MAGIC))
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Invalid GameDB size")
    dec = zlib.decompressobj()
    decoded = dec.decompress(data[12:], size + 1)
    if not dec.eof or dec.unused_data or len(decoded) != size or not decoded.endswith(b"\n"):
        raise ValueError("Truncated or extended GameDB")
    prior = None
    langs = Counter()
    ids = set()
    works = set()
    for line in decoded.decode("utf-8").splitlines():
        key, lang, name = line.split("\t")
        work = PLATFORM_KEY.fullmatch(key)
        if ((not VALID_ID.fullmatch(key) and not work) or lang not in LANGUAGES or not name or
                len(name.encode()) > 512 or (prior and (key, lang) <= prior)):
            raise ValueError("Invalid or ambiguous GameDB label")
        prior = key, lang
        langs[lang] += 1
        (works if work else ids).add(key)
    return len(ids), langs, sum(key.startswith("04") for key in ids), len(works)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, help="Query Wikidata and write a separate snapshot for review")
    opts = ap.parse_args()
    if opts.candidate:
        if opts.candidate.resolve() == SEED.resolve():
            ap.error("Review the candidate before promoting it")
        data = build(fetch_labels(), fetch_labels(platform=True))
        count, langs, native, works = check(data, approved=False)
        opts.candidate.write_bytes(data)
        print("Review candidate SHA-256", hashlib.sha256(data).hexdigest())
    else:
        count, langs, native, works = check(SEED.read_bytes())
    print(f"GameDB CC0 snapshot, {count} IDs ({native} native), {works} works, {sum(langs.values())} labels")
    if opts.candidate:
        print(dict(langs))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zlib.error) as exc:
        sys.exit(str(exc))
