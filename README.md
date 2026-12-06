# APLZ v4 (`.aplz`) — Apple Silicon UMA Heterogeneous Archiver

[![CI](https://github.com/perro1214/APLZ-Apple_Parallel_LZ/actions/workflows/ci.yml/badge.svg)](https://github.com/perro1214/APLZ-Apple_Parallel_LZ/actions/workflows/ci.yml)

[日本語版 README はこちら](README.ja.md)

**APLZ (`aplz`)** is a lossless compressor and native archive format engineered from the ground up for **Apple Silicon (M1–M4+)** Unified Memory Architecture (UMA).

Instead of forcing sequential LZ parsing onto a GPU or wrapping directories in opaque `.tar` streams, APLZ v4 coordinates **CPU P-cores + E-cores + Apple GPU** across a shared 3-slot asynchronous pipeline, combined with **FastCDC content-defined deduplication**, **type-aware Solid Grouping**, and **O(1) 256 KiB block-level random-access extraction**.

---

## Key Features

- **Apple Silicon 32-way Symmetry**: 32-way SIMD-group Coalesced rANS maps 1:1 to Apple GPU's 32-wide SIMD-group and ARM64's 32×128-bit NEON register file (`uint32x4_t × 8`), producing **bit-identical archives** across GPU and CPU paths.
- **Zero-Cold-Start Hybrid CPU/GPU Dispatch**:
  - Small/medium one-shot CLI files (`< 384 MiB`): runs 100% on CPU ARM64 NEON (`vqtbl1q_u8` 32-way rANS decode, L1D-fused 1-pass 64-bit 1-multiply 4-way ILP rANS encode) with **0 ms Metal startup overhead**, plus direct zero-copy pack output into the streaming writer and instant `RAW` bypass on high-entropy (`H > 7.82`) LZ-incompressible blocks.
  - Large files (`>= 384 MiB`): warms up Metal asynchronously in the background while CPU processes initial batches, then seamlessly transitions to the **3-slot async pipeline (`CPU LZ+Xform || Apple GPU rANS || Zero-Copy Pack + Async Write`)**.
- **OpenZL-Style Per-Block Reversible Transforms**: Automatic per-block probe selects `SHUFFLE2` (FP16/BF16 AI weights with per-plane rANS + high-entropy plane RAW bypass), `SHUFFLE4` (FP32/Int32 telemetry & tensors), `ARM64_BCJ` (Apple Silicon Mach-O executables), or `RAW`/`RLE` bypass.
- **Native `.aplz` v4 Container (No Temporary `.tar`)**:
  - **Normalized FastCDC** (8-byte parallel addition-tree Gear Hash, 16–256 KiB chunks, 160-bit content fingerprint) with **APFS/NVMe-tuned async I/O**: 24-worker `getattrlistbulk(2)` directory scan, persistent native I/O thread pool (`AszIoPool` with per-worker semaphore wakeup, up to 48 threads for small-file `openat` IOPS), L2-fused 1-pass medium-file batches, RAM-aware (`host_statistics64`) auto-switching between `F_NOCACHE` parallel `pread` + decoupled FastCDC and `mmap + F_RDADVISE`, half-duplex NVMe R/W arbitration, 3-slot × 52 MiB (`>= 512 MiB`) / 24 MiB (`16–512 MiB`) zero-copy `F_ALLOCATEALL` + `F_NOCACHE` streaming writes, and a byte-budgeted Pack LRU cache (up to 16 slots / 160 MiB) for fast extraction & verification.
  - **Type-Aware Solid Grouping** packs small files (`< 64 KiB`) by data class (`TEXT` / `CODE` / `NUM` / `MEDIA` / `BIN`) sorted by extension for strong cross-file LZ compression while capping Solid Packs at 4 MiB.
  - **O(1) Listing & 256 KiB Block Random-Access Extraction**: List any archive in milliseconds from its compressed EOF Central Directory, or extract a single file from a multi-GB archive by decoding only the 1–2 overlapping 256 KiB blocks.
- **Triple-Layer Integrity & Security**: 3-way parallel hardware-accelerated ARM64 CRC32C with $\text{GF}(2)$ `crc32c_combine` verifies Header, Packs, 256 KiB Blocks, Chunks, and Files. Strict path sanitization blocks Zip-Slip and symlink-escape attacks.

---

## Installation (macOS / Apple Silicon)

```bash
# Install to ~/.local/bin/aplz (no sudo required)
./install.sh

# Or system-wide (/usr/local/bin/aplz)
./install.sh --system

# Register macOS Finder Quick Actions / Services ("APLZ で圧縮" / "APLZ で解凍")
./setup_finder.sh

# Uninstall
./install.sh --uninstall
./setup_finder.sh --uninstall
```

### Build & Test from Source

```bash
./build.sh test
```

---

## CLI Usage

```bash
# Create an archive from files and/or directories (-1 fast, -3 default, -6 high)
aplz c -3 -o backup.aplz ./my_project
aplz c -1 --no-dedup -o fast.aplz ./large_file.bin

# List archive contents & dedup summary (O(1) footer read)
aplz l backup.aplz

# Verify full integrity without writing to disk
aplz t backup.aplz

# Extract entire archive
aplz x backup.aplz -C ./restored

# Extract a single file or subfolder via O(1) 256 KiB block random access
aplz x backup.aplz -C ./restored my_project/src/main.cpp

# Directly decompress a single-file archive
aplz d archive.aplz restored.bin
```

---

## Benchmarks (Apple M4, End-to-End File-to-File)

Measured on Apple M4 (10-core CPU / 10-core GPU, UMA, macOS, `aplz` v4.0.0). All runs verified byte-for-byte with `cmp` / `dircmp`. Built-in macOS ZIP baselines use `ditto -c -k --sequesterRsrc [--keepParent]` / `ditto -x -k` (Finder "Compress" / Archive Utility) and `/usr/bin/zip` / `/usr/bin/unzip` (Info-ZIP 3.0).

### 1. Realistic Mixed Directory (979 files, 92.2 MiB: 3-snapshot repo + 2-gen FP16 weights + FP32 telemetry + Mach-O)

| Tool | Archive Size | Ratio | Pack | Full Extract | List | 1-File Extract |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`aplz -1`** | **24.93 MiB** | **27.0%** | **39.4 ms** | **65.9 ms** | **3.0 ms** | **4.25 ms** |
| **`aplz -3`** | **24.35 MiB** | **26.4%** | **43.9 ms** | **63.3 ms** | **3.1 ms** | **4.14 ms** |
| `tar+zstd -1 -T0` | 53.15 MiB | 57.7% | 362.7 ms | 410.3 ms | 67.5 ms | 66.65 ms |
| `tar+zstd -3 -T0` | 49.25 MiB | 53.4% | 379.9 ms | 446.4 ms | 73.0 ms | 72.70 ms |
| `tar+lz4 -1` | 68.37 MiB | 74.2% | 457.4 ms | 448.0 ms | 50.9 ms | 52.11 ms |
| `ditto -c -k` (macOS Finder ZIP) | 56.01 MiB | 60.8% | 2,379.6 ms | 796.8 ms | — | — |
| `zip -r` / `unzip` (macOS CLI ZIP) | 55.61 MiB | 60.3% | 2,176.7 ms | 687.0 ms | 5.4 ms | 14.90 ms |

### 2. Large Multi-GB Mixed Directories (`aplz -3` default)

| Workload | Input -> Output (Ratio) | Dedup Saved | Pack Throughput (Time) | Verify (`t`) | Peak RSS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **3.61 GiB Real-World Tree** (19,375 files, 2,633 dirs; cold SSD B2 under high memory pressure) | 3.61 GiB -> **1.76 GiB (48.67%)** | 1.35 GiB (37.3%) | **1,916 MB/s (1.93 s)** | **8,138 MB/s (0.45 s)** | **730–854 MiB** |
| **959 MiB Mixed Directory** (1,118 files: small/medium/huge; RAM-resident) | 959.1 MiB -> **231.2 MiB (24.11%)** | 696.8 MiB (72.7%) | **6,739 MB/s (0.14 s)** | **8,303 MB/s (0.12 s)** | **451 MiB** |

### 3. Large Single File — 1.00 GiB Heterogeneous (`FP32 + FP16 + Mach-O + Mixed`)

| Tool | Ratio | Archive Size | Compress | Decompress (`d`) | Extract (`x`) | Verify (`t`) / List (`l`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`aplz -1`** | **38.18%** | **391.0 MiB** | **4,666 MB/s (0.22 s)** | **2,961 MB/s (0.35 s)** | **2,393 MB/s (0.43 s)** | Verify `0.11 s` (**9,690 MB/s**) / List `4.2 ms` |
| **`aplz -3`** | **37.49%** | **383.9 MiB** | **3,289 MB/s (0.31 s)** | **2,404 MB/s (0.43 s)** | **2,379 MB/s (0.43 s)** | Verify `0.10 s` (**10,371 MB/s**) / List `3.7 ms` |
| `aplz -1 --no-dedup` | 58.09% | 594.8 MiB | 2,655 MB/s (0.39 s) | 2,214 MB/s (0.46 s) | 2,029 MB/s (0.50 s) | Verify `0.14 s` (7,423 MB/s) / List `4.1 ms` |
| `zstd -3 -T0` | 66.22% | 678.1 MiB | 1,945 MB/s (0.53 s) | 926 MB/s (1.11 s) | — | — |
| `ditto -c -k` (macOS Finder ZIP) | 67.81% | 694.3 MiB | 42 MB/s (24.55 s) | — | 624 MB/s (1.64 s) | — |
| `zip` / `unzip` (macOS CLI ZIP) | 67.71% | 693.3 MiB | 40 MB/s (25.77 s) | — | 182 MB/s (5.63 s) | Verify `5.46 s` (188 MB/s) / List `2.8 ms` |

### 4. Single Files — 256 MiB (`aplz` vs `zstd` vs `lz4` vs macOS `ditto` / `zip`)

| Dataset | `aplz -1` (Ratio / Comp / Dec) | `aplz -3` (Ratio / Comp / Dec) | `zstd -3 -T0` (Ratio / Comp / Dec) | `lz4 -1` (Ratio / Comp / Dec) | `ditto -c -k` (Finder ZIP) | `zip` / `unzip` (CLI ZIP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Source+Docs** | 1.6% / 7,928 / **3,635 MB/s** | 1.5% / 7,474 / 3,254 MB/s | **0.7%** / **9,373** / 3,314 MB/s | 33.0% / 955 / 2,026 MB/s | 21.1% / 73 / 1,579 MB/s | 21.1% / 68 / 246 MB/s |
| **Mach-O ARM64** | **1.9%** / **7,863** / **3,329 MB/s** | **1.8%** / **7,348** / **3,279 MB/s** | 39.8% / 1,879 / 1,206 MB/s | 57.4% / 746 / 1,795 MB/s | 41.8% / 38 / 752 MB/s | 41.8% / 36 / 178 MB/s |
| **FP16 Weights** | **84.1%** / 3,097 / **3,956 MB/s** | **84.1%** / 3,185 / **4,030 MB/s** | 91.6% / **3,632** / 1,213 MB/s | 100.0% / 2,862 / 2,581 MB/s | 92.0% / 43 / 490 MB/s | 91.8% / 41 / 168 MB/s |
| **FP32 Telemetry** | **41.0%** / **2,843** / **4,254 MB/s** | **38.4%** / **2,150** / **4,040 MB/s** | 75.5% / 1,191 / 1,029 MB/s | 99.9% / 1,692 / 2,237 MB/s | 73.6% / 37 / 525 MB/s | 73.6% / 36 / 175 MB/s |
| **Mixed Real** | **48.2%** / **3,951** / **4,190 MB/s** | **48.1%** / **3,764** / **3,788 MB/s** | 58.0% / 3,295 / 1,972 MB/s | 72.6% / 1,262 / 2,158 MB/s | 63.7% / 52 / 945 MB/s | 63.7% / 49 / 214 MB/s |

> **Tip**: For unique large numeric tensors without cross-chunk redundancy, `--no-dedup` bypasses FastCDC and streams 16 MiB packs directly with low peak RSS (e.g., `FP16 Weights` up to **4,145 MB/s** compress / **4,524 MB/s** decompress, `FP32 Telemetry` up to **3,367 MB/s** compress / **4,872 MB/s** decompress).

---

## Project Layout

- [SPEC.md](SPEC.md) — Full mathematical & binary format specification
- [src/rans/](src/rans/) — 32-way Coalesced rANS core (Metal GPU + ARM64 NEON + Scalar reference)
- [src/engine/](src/engine/) — 3-slot UMA heterogeneous block engine (`ASZ2`: LZ + NEON transforms + GPU/CPU rANS + `decompress_range`)
- [src/archive/](src/archive/) — `.aplz` v4 native container, FastCDC deduplication, Solid Grouping, and `aplz` CLI
- [tests/](tests/) — Automated verification suite and Phase 1 / Phase 2 benchmarks
- [build.sh](build.sh) / [install.sh](install.sh) / [setup_finder.sh](setup_finder.sh) — Build, install, and macOS Finder Services scripts
