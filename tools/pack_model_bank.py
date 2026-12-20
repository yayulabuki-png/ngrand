#!/usr/bin/env python3
"""Pack the nine converted Piano-SSM models into one selectable .pssmb file.

The bundle stores the original .ssmw model payloads unchanged. Each entry is
64-byte aligned and protected by CRC-32. The compact index is little-endian.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import zlib

MAGIC = b"PSSMB001"
VERSION = 1
HEADER = struct.Struct("<8sIIQQ")
ENTRY = struct.Struct("<4sIIIQQII64s10I")
YEARS_OFFSET = 44
EXPECTED = {
    f"PianoSSM_{arch}_MH_maestro_all_{rate}.ssmw"
    for arch in ("S", "L", "XL")
    for rate in (16000, 24000, 44100)
}
ARCH_ORDER = {"S": 0, "L": 1, "XL": 2}
ALIGNMENT = 64


def align(value):
    return (value + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def parse_model(path):
    filename = os.path.basename(path)
    match = re.fullmatch(r"PianoSSM_(S|L|XL)_MH_maestro_all_(16000|24000|44100)\.ssmw", filename)
    if not match:
        raise ValueError(f"unexpected model filename: {filename}")
    arch, rate_text = match.groups()
    data = open(path, "rb").read()
    if len(data) < 128 or data[:8] != b"PSSMW001":
        raise ValueError(f"invalid .ssmw model: {filename}")
    header = struct.unpack_from("<7I", data, 8)
    sample_rate, midi_rate, frame_samples, layers, heads, state_size = header[:6]
    expected_state = {"S": 64, "L": 128, "XL": 256}[arch]
    if sample_rate != int(rate_text) or state_size != expected_state or layers != 4 or heads != 10:
        raise ValueError(f"metadata mismatch in {filename}")
    years = struct.unpack_from("<10I", data, YEARS_OFFSET)
    if tuple(years) != (2004, 2006, 2008, 2009, 2011, 2013, 2014, 2015, 2017, 2018):
        raise ValueError(f"unexpected head-year list in {filename}")
    return {
        "arch": arch,
        "sample_rate": sample_rate,
        "state_size": state_size,
        "head_count": heads,
        "years": list(years),
        "id": f"{arch}_{sample_rate}",
        "file_name": filename,
        "data": data,
        "bytes": len(data),
        "crc32": zlib.crc32(data) & 0xFFFFFFFF,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True, help="directory containing the nine .ssmw files")
    parser.add_argument("--out", required=True, help="output .pssmb file")
    parser.add_argument("--manifest", help="optional JSON manifest path")
    args = parser.parse_args()

    files = sorted(
        os.path.join(args.models, name)
        for name in os.listdir(args.models)
        if name.endswith(".ssmw")
    )
    names = {os.path.basename(path) for path in files}
    if names != EXPECTED:
        raise SystemExit(f"model set mismatch: missing={sorted(EXPECTED - names)}, extra={sorted(names - EXPECTED)}")

    models = [parse_model(path) for path in files]
    data_offset = align(HEADER.size + ENTRY.size * len(models))
    cursor = data_offset
    for model in models:
        cursor = align(cursor)
        model["offset"] = cursor
        cursor += model["bytes"]

    bundle = bytearray(data_offset)
    for model in models:
        if len(bundle) < model["offset"]:
            bundle.extend(b"\0" * (model["offset"] - len(bundle)))
        bundle.extend(model["data"])

    bundle[:HEADER.size] = HEADER.pack(MAGIC, VERSION, len(models), HEADER.size, data_offset)
    for i, model in enumerate(models):
        arch_field = model["arch"][0].encode("ascii").ljust(4, b"\0")
        id_bytes = model["id"].encode("ascii")
        entry = ENTRY.pack(
            arch_field,
            model["sample_rate"],
            model["state_size"],
            model["head_count"],
            model["offset"],
            model["bytes"],
            model["crc32"],
            len(id_bytes),
            id_bytes.ljust(64, b"\0"),
            *model["years"],
        )
        start = HEADER.size + i * ENTRY.size
        bundle[start:start + ENTRY.size] = entry

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as stream:
        stream.write(bundle)

    manifest = {
        "format": "PSSMB001",
        "version": VERSION,
        "bundle": os.path.basename(args.out),
        "bytes": len(bundle),
        "sha256": hashlib.sha256(bundle).hexdigest(),
        "models": [
            {k: v for k, v in model.items() if k not in ("data",)}
            for model in models
        ],
    }
    if args.manifest:
        os.makedirs(os.path.dirname(os.path.abspath(args.manifest)), exist_ok=True)
        with open(args.manifest, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
    print(f"Packed {len(models)} selectable models into {args.out} ({len(bundle):,} bytes)")
    for model in models:
        print(f"  {model['id']:8s} P={model['state_size']:3d} heads={model['head_count']} {model['bytes']:,} bytes")


if __name__ == "__main__":
    main()
