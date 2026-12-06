# APLZ v4 (`.aplz`) — Apple Silicon UMA 異種協調アーカイバ

[![CI](https://github.com/perro1214/APLZ-Apple_Parallel_LZ/actions/workflows/ci.yml/badge.svg)](https://github.com/perro1214/APLZ-Apple_Parallel_LZ/actions/workflows/ci.yml)

[English README](README.md)

**APLZ（`aplz`）** は、Apple Silicon（M1〜M4+）のユニファイドメモリアーキテクチャ（UMA）とハードウェア構造から逆算して設計した、次世代ロスレス圧縮・ネイティブアーカイブツールです。

CPU の P-core・E-core と Apple GPU を 3 スロット完全非同期パイプラインで協調動作させ、さらに **FastCDC 内容定義チャンク重複排除**、**型別 Solid Grouping**、**256 KiB ブロック単位の O(1) 部分ランダムアクセス展開** を単一バイナリフォーマット `.aplz`（v4）に統合しています。

---

## 主な特長

- **Apple Silicon「32-way 対称性」**: Apple GPU の SIMD-group 幅（32）と ARM64 NEON の 128-bit レジスタ群（32 本、`uint32x4_t × 8`）に 1:1 対応する **32-way Coalesced rANS** を採用。GPU と CPU で **1 ビット残らず完全一致** する出力を生成します。
- **Zero-Cold-Start Hybrid CPU/GPU 制御**:
  - 小〜中ファイル（`< 384 MiB`）: Metal 起動コストを避け、ARM64 NEON（`vqtbl1q_u8` 32-way rANS 復号・L1D 融合 1 パス 64-bit 1 乗算 4-way ILP 符号化）で起動遅延 0 ms のまま完走。出力バッファへのゼロコピー直書出および高エントロピー（`H > 7.82`）LZ 失敗ブロックの即 `RAW` バイパスを実装。
  - 大ファイル（`>= 384 MiB`）: 先頭バッチを CPU で即時処理しつつ裏側で Metal を非同期初期化し、完了次第 **3 スロット並列パイプライン（CPU LZ+前処理 || Apple GPU rANS || ゼロコピー直出力＋非同期書出）** へ自動移行。
- **OpenZL 型ブロック別可逆前処理**: 256 KiB ブロックごとに高速プローブを行い、`SHUFFLE2`（FP16/BF16 AI 重み・プレーン別 rANS＋高エントロピー仮数部 RAW バイパス）、`SHUFFLE4`（FP32/Int32 数値・科学技術データ）、`ARM64_BCJ`（Apple Silicon Mach-O 実行バイナリ）、`RAW`/`RLE` を自動選択。
- **一時 `.tar` 廃止の `.aplz` v4 ネイティブコンテナ**:
  - **正規化 FastCDC**（8 バイト並列加算木 Gear Hash, 16〜256 KiB, 160-bit 強指紋）と **APFS/NVMe 最適化非同期 I/O パイプライン**: 24 ワーカー `getattrlistbulk(2)` ディレクトリ走査、ワーカー別セマフォ起床の永続ネイティブ I/O スレッドプール（`AszIoPool`、小ファイル `openat` 最大 48 スレッド）、L2 融合 1 パス中ファイル並列処理、`host_statistics64` による RAM 連動の `F_NOCACHE` 並列 `pread`＋デカップリング FastCDC / `mmap + F_RDADVISE` 自動切替、NVMe 半二重 R/W 調停、52 MiB (`>= 512 MiB`) / 24 MiB (`16–512 MiB`) × 3 スロットのゼロコピー `F_ALLOCATEALL`＋`F_NOCACHE` ストリーミング書出、およびバイト予算制 Pack LRU キャッシュ（最大 16 スロット / 160 MiB）を搭載。
  - **型別 Solid Grouping** により、64 KiB 未満の小ファイルをデータ種別（`TEXT`/`CODE`/`NUM`/`MEDIA`/`BIN`）かつ拡張子順で 4 MiB 上限の Solid Pack へ集約。
  - **O(1) 一覧表示＆部分展開**: 末尾の圧縮セントラルディレクトリを読むだけで数 ms で一覧表示し、巨大アーカイブから 1 ファイルだけ取り出す場合も該当する 256 KiB ブロックのみを選択復号します。
- **3 重整合性検証と安全性**: 3-way 並列 ARM64 ハードウェア CRC32C と $\text{GF}(2)$ 結合により Header・Pack・256 KiB Block・Chunk・File を全層検証。Zip-Slip およびシンボリックリンク経由のディレクトリ逸脱を厳格に拒否します。

---

## インストール（macOS / Apple Silicon）

```bash
# ~/.local/bin/aplz へインストール（sudo 不要）
./install.sh

# システム全体（/usr/local/bin/aplz）へインストールする場合
./install.sh --system

# macOS Finder「サービス / クイックアクション」登録（APLZ で圧縮 / APLZ で解凍）
./setup_finder.sh

# アンインストール
./install.sh --uninstall
./setup_finder.sh --uninstall
```

### ソースからのビルド & 自動テスト

```bash
./build.sh test
```

---

## CLI の使い方

```bash
# ファイルやディレクトリを .aplz へ圧縮 (-1 高速 / -3 標準 / -6 高圧縮)
aplz c -3 -o backup.aplz ./my_project
aplz c -1 --no-dedup -o fast.aplz ./large_file.bin

# アーカイブ内容と重複排除サマリを O(1) で一覧表示
aplz l backup.aplz

# ディスクへ書き出さずに全層 CRC32C 整合性を検証
aplz t backup.aplz

# アーカイブ全体を展開
aplz x backup.aplz -C ./restored

# 特定ファイル / サブフォルダのみを O(1) ブロック部分展開
aplz x backup.aplz -C ./restored my_project/src/main.cpp

# 単一ファイルアーカイブを直接解凍
aplz d archive.aplz restored.bin
```

---

## 実測ベンチマーク（Apple M4, End-to-End ファイル対ファイル）

測定環境: Apple M4（10-core CPU / 10-core GPU, UMA, macOS, `aplz` v4.0.0）。すべて `cmp` / `dircmp` によるバイト完全一致を確認済みです。macOS 標準 ZIP の比較対象として、Finder「圧縮」/アーカイブユーティリティの実体である `ditto -c -k --sequesterRsrc [--keepParent]` / `ditto -x -k` と、標準 CLI の `/usr/bin/zip` / `/usr/bin/unzip`（Info-ZIP 3.0）を含めています。

### 1. 実プロジェクトディレクトリ（979 ファイル / 92.2 MiB：3 世代ソース＋FP16 重み 2 世代＋FP32 テレメトリ＋Mach-O）

| ツール | 圧縮後サイズ | 圧縮率 | 圧縮 | 全展開 | 一覧 (`l`/`-t`) | 1 ファイル部分展開 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`aplz -1`** | **24.93 MiB** | **27.0%** | **39.4 ms** | **65.9 ms** | **3.0 ms** | **4.25 ms** |
| **`aplz -3`** | **24.35 MiB** | **26.4%** | **43.9 ms** | **63.3 ms** | **3.1 ms** | **4.14 ms** |
| `tar+zstd -1 -T0` | 53.15 MiB | 57.7% | 362.7 ms | 410.3 ms | 67.5 ms | 66.65 ms |
| `tar+zstd -3 -T0` | 49.25 MiB | 53.4% | 379.9 ms | 446.4 ms | 73.0 ms | 72.70 ms |
| `tar+lz4 -1` | 68.37 MiB | 74.2% | 457.4 ms | 448.0 ms | 50.9 ms | 52.11 ms |
| `ditto -c -k`（macOS Finder 標準 ZIP） | 56.01 MiB | 60.8% | 2,379.6 ms | 796.8 ms | — | — |
| `zip -r` / `unzip`（macOS CLI 標準 ZIP） | 55.61 MiB | 60.3% | 2,176.7 ms | 687.0 ms | 5.4 ms | 14.90 ms |

### 2. 大規模 GB 級混合ディレクトリ（`aplz -3` 標準）

| ワークロード | 入力 → 出力 (圧縮率) | 重複排除削減 | 圧縮速度 (時間) | 検証 (`t`) | ピーク RSS |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **3.61 GiB 実ディレクトリ**（19,375 ファイル / 2,633 ディレクトリ、高メモリ圧・巨大ファイルコールド SSD 読込） | 3.61 GiB → **1.76 GiB (48.67%)** | 1.35 GiB (37.3%) | **1,916 MB/s (1.93 秒)** | **8,138 MB/s (0.45 秒)** | **730–854 MiB** |
| **959 MiB 混合ディレクトリ**（1,118 ファイル：小・中・大ファイル混在、RAM キャッシュ常駐） | 959.1 MiB → **231.2 MiB (24.11%)** | 696.8 MiB (72.7%) | **6,739 MB/s (0.14 秒)** | **8,303 MB/s (0.12 秒)** | **451 MiB** |

### 3. 大容量単一ファイル — 1.00 GiB 混在データ（`FP32 + FP16 + Mach-O + Mixed`）

| ツール | 圧縮率 | 出力サイズ | 圧縮速度 | 解凍 (`d`) | 展開 (`x`) | 検証 (`t`) / 一覧 (`l`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`aplz -1`** | **38.18%** | **391.0 MiB** | **4,666 MB/s (0.22 秒)** | **2,961 MB/s (0.35 秒)** | **2,393 MB/s (0.43 秒)** | 検証 `0.11 秒` (**9,690 MB/s**) / 一覧 `4.2 ms` |
| **`aplz -3`** | **37.49%** | **383.9 MiB** | **3,289 MB/s (0.31 秒)** | **2,404 MB/s (0.43 秒)** | **2,379 MB/s (0.43 秒)** | 検証 `0.10 秒` (**10,371 MB/s**) / 一覧 `3.7 ms` |
| `aplz -1 --no-dedup` | 58.09% | 594.8 MiB | 2,655 MB/s (0.39 秒) | 2,214 MB/s (0.46 秒) | 2,029 MB/s (0.50 秒) | 検証 `0.14 秒` (7,423 MB/s) / 一覧 `4.1 ms` |
| `zstd -3 -T0` | 66.22% | 678.1 MiB | 1,945 MB/s (0.53 秒) | 926 MB/s (1.11 秒) | — | — |
| `ditto -c -k`（macOS Finder 標準 ZIP） | 67.81% | 694.3 MiB | 42 MB/s (24.55 秒) | — | 624 MB/s (1.64 秒) | — |
| `zip` / `unzip`（macOS CLI 標準 ZIP） | 67.71% | 693.3 MiB | 40 MB/s (25.77 秒) | — | 182 MB/s (5.63 秒) | 検証 `5.46 秒` (188 MB/s) / 一覧 `2.8 ms` |

### 4. 単一ファイル — 256 MiB（`aplz` vs `zstd` vs `lz4` vs macOS 標準 `ditto` / `zip`）

| データセット | `aplz -1` (圧縮率 / 圧縮 / 解凍) | `aplz -3` (圧縮率 / 圧縮 / 解凍) | `zstd -3 -T0` (圧縮率 / 圧縮 / 解凍) | `lz4 -1` (圧縮率 / 圧縮 / 解凍) | `ditto -c -k` (Finder ZIP) | `zip` / `unzip` (CLI ZIP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Source+Docs** | 1.6% / 7,928 / **3,635 MB/s** | 1.5% / 7,474 / 3,254 MB/s | **0.7%** / **9,373** / 3,314 MB/s | 33.0% / 955 / 2,026 MB/s | 21.1% / 73 / 1,579 MB/s | 21.1% / 68 / 246 MB/s |
| **Mach-O ARM64** | **1.9%** / **7,863** / **3,329 MB/s** | **1.8%** / **7,348** / **3,279 MB/s** | 39.8% / 1,879 / 1,206 MB/s | 57.4% / 746 / 1,795 MB/s | 41.8% / 38 / 752 MB/s | 41.8% / 36 / 178 MB/s |
| **FP16 Weights** | **84.1%** / 3,097 / **3,956 MB/s** | **84.1%** / 3,185 / **4,030 MB/s** | 91.6% / **3,632** / 1,213 MB/s | 100.0% / 2,862 / 2,581 MB/s | 92.0% / 43 / 490 MB/s | 91.8% / 41 / 168 MB/s |
| **FP32 Telemetry** | **41.0%** / **2,843** / **4,254 MB/s** | **38.4%** / **2,150** / **4,040 MB/s** | 75.5% / 1,191 / 1,029 MB/s | 99.9% / 1,692 / 2,237 MB/s | 73.6% / 37 / 525 MB/s | 73.6% / 36 / 175 MB/s |
| **Mixed Real** | **48.2%** / **3,951** / **4,190 MB/s** | **48.1%** / **3,764** / **3,788 MB/s** | 58.0% / 3,295 / 1,972 MB/s | 72.6% / 1,262 / 2,158 MB/s | 63.7% / 52 / 945 MB/s | 63.7% / 49 / 214 MB/s |

> **ヒント**: チャンク間重複がない単一の数値テンソル・AI 重みファイルでは、`--no-dedup` を指定することで FastCDC 走査を省略し 16 MiB 単位で省 RSS ダイレクト圧縮できます（`FP16 Weights`: 圧縮 **4,145 MB/s** / 解凍 **4,524 MB/s**、`FP32 Telemetry`: 圧縮 **3,367 MB/s** / 解凍 **4,872 MB/s**）。

---

## ディレクトリ構成

- [SPEC.md](SPEC.md) — 詳細設計・数理・バイナリ仕様書
- [src/rans/](src/rans/) — 32-way Coalesced rANS コア（Metal GPU / ARM64 NEON / Scalar リファレンス）
- [src/engine/](src/engine/) — 3 スロット UMA 異種協調ブロックエンジン（`ASZ2`）
- [src/archive/](src/archive/) — `.aplz` v4 ネイティブコンテナ・FastCDC・Solid Grouping・`aplz` CLI
- [tests/](tests/) — 自動検証スイートおよびベンチマーク
- [build.sh](build.sh) / [install.sh](install.sh) / [setup_finder.sh](setup_finder.sh) — ビルド・インストール・macOS Finder サービス登録スクリプト
