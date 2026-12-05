// asz_archiver.h — APLZ-X Phase 3: `.asz` ネイティブアーカイバ本体
//
// 機能:
//   - ディレクトリ・複数ファイル一括アーカイブ (一時 .tar 完全廃止)
//   - 小ファイル (< 64 KiB) 型別 Solid Grouping (TEXT / CODE / NUMERIC / MEDIA / BINARY, 上限 4 MiB/Pack)
//   - 大ファイル (>= 64 KiB) 並列 FastCDC 重複排除 + ゼロコピー連続スパン直圧縮 (上限 32 MiB/Pack)
//   - O(1) フッタ読み取り一覧表示 (`list`)
//   - 256 KiB ブロック単位ランダムアクセス部分展開 (`extract` with filters → `HeteroEngine::decompress_range`)
//   - パック・ブロック・ファイル 3 重 CRC32C 整合性検査 (`verify`) + Zip-Slip 完全防御
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/time.h>
#if defined(__APPLE__)
#include <sys/attr.h>
#include <sys/vnode.h>
#include <mach/mach.h>
#endif

#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <functional>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <memory>

#include "aplz_format.h"
#include "aplz_fastcdc.h"
#include "../engine/hetero_engine.h"

// 非同期パック圧縮へ mmap 領域の寿命を安全に受け渡す RAII ガード
struct AszMappedFileGuard {
    void*  ptr  = MAP_FAILED;
    size_t size = 0u;
    int    fd   = -1;
    AszMappedFileGuard(void* p, size_t s, int f) : ptr(p), size(s), fd(f) {}
    ~AszMappedFileGuard() {
        if (ptr != MAP_FAILED && size > 0u) munmap(ptr, size);
        if (fd >= 0) close(fd);
    }
    AszMappedFileGuard(const AszMappedFileGuard&) = delete;
    AszMappedFileGuard& operator=(const AszMappedFileGuard&) = delete;
};

static inline bool asz_read_all_fd(int fd, uint8_t* dst, size_t len) {
    size_t got = 0u;
    while (got < len) {
        ssize_t r = read(fd, dst + got, len - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

static inline bool asz_pread_all_fd(int fd, uint8_t* dst, size_t len, off_t off) {
    size_t got = 0u;
    while (got < len) {
        ssize_t r = pread(fd, dst + got, len - got, off + (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

struct AszCreateOptions {
    uint32_t level        = 3u;   // 1 (--fast) / 3 (--default) / 6 (--high)
    bool     enable_dedup = true; // FastCDC 重複排除 ON/OFF
    bool     enable_solid = true; // 小ファイル型別 Solid Grouping ON/OFF
};

struct AszCreateStats {
    uint64_t total_raw_bytes     = 0u;
    uint64_t unique_raw_bytes    = 0u;
    uint64_t dedup_saved_bytes   = 0u;
    uint64_t final_archive_bytes = 0u;
    uint32_t num_files           = 0u;
    uint32_t num_dirs            = 0u;
    uint32_t num_symlinks        = 0u;
    uint32_t num_packs           = 0u;
    uint32_t num_chunks_total    = 0u;
    uint32_t num_chunks_unique   = 0u;
    double   elapsed_s           = 0.0;
};

struct AszExtractStats {
    uint64_t extracted_bytes = 0u;
    uint32_t extracted_files = 0u;
    uint32_t extracted_dirs  = 0u;
    uint32_t extracted_links = 0u;
    uint32_t packs_decoded   = 0u;
    uint32_t blocks_decoded  = 0u; // 部分展開時に実際に復号した 256 KiB ブロック数
    bool     used_partial    = false;
    double   elapsed_s       = 0.0;
};

struct AszListEntry {
    std::string path;
    std::string target;
    uint64_t    raw_size;
    uint64_t    mtime_ns;
    uint32_t    file_crc32c;
    uint32_t    num_extents;
    uint16_t    mode;
    uint8_t     entry_type;
    uint8_t     solid_class;
};

struct AszArchiveSummary {
    uint32_t version             = 0u;
    uint32_t flags               = 0u;
    uint32_t level               = 0u;
    uint64_t archive_bytes       = 0u;
    uint64_t total_raw_bytes     = 0u;
    uint64_t unique_chunk_bytes  = 0u;
    uint32_t num_packs           = 0u;
    uint32_t num_chunks          = 0u;
    uint32_t num_entries         = 0u;
    uint32_t num_extents         = 0u;
    uint32_t dir_comp_bytes      = 0u;
};

struct AszParsedDir {
    AszFileHeader              fhdr;
    AszDirHeader               dhdr;
    std::vector<AszPackDesc>   packs;
    std::vector<AszChunkDesc>  chunks;
    std::vector<AszEntryDesc>  entries;
    std::vector<AszExtentDesc> extents;
    std::string                str_pool;

    std::string entry_path(const AszEntryDesc& e) const {
        return str_pool.substr(e.path_off, e.path_len);
    }
    std::string entry_target(const AszEntryDesc& e) const {
        return (e.target_len > 0u) ? str_pool.substr(e.target_off, e.target_len) : std::string();
    }
};

// ─── ファイルシステム補助 ──────────────────────────────────────────────────────
// 既存親ディレクトリ (/tmp -> /private/tmp 等のOSシンボリックリンク) を許容する mkdir -p
static inline bool asz_mkdir_p(const std::string& dir_path) {
    if (dir_path.empty()) return true;
    std::string cur;
    size_t i = 0u;
    if (dir_path[0] == '/') { cur = "/"; i = 1u; }
    while (i < dir_path.size()) {
        size_t j = dir_path.find('/', i);
        if (j == std::string::npos) j = dir_path.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur.append(dir_path, i, j - i);
            struct stat st;
            if (stat(cur.c_str(), &st) != 0) {
                if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
            } else if (!S_ISDIR(st.st_mode)) {
                return false;
            }
        }
        i = j + 1u;
    }
    return true;
}

// 展開先 base_dir 配下の相対ディレクトリをシンボリックリンク辿り禁止で安全に作成
static inline bool asz_mkdir_rel_safe(const std::string& base_dir, const std::string& rel_dir) {
    if (rel_dir.empty()) return true;
    std::string cur = base_dir;
    size_t i = 0u;
    while (i < rel_dir.size()) {
        size_t j = rel_dir.find('/', i);
        if (j == std::string::npos) j = rel_dir.size();
        if (j > i) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur.append(rel_dir, i, j - i);
            struct stat st;
            if (lstat(cur.c_str(), &st) != 0) {
                if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
            } else if (!S_ISDIR(st.st_mode)) {
                // アーカイブ内シンボリックリンク経由の外部ディレクトリ逸脱を拒否!
                return false;
            }
        }
        i = j + 1u;
    }
    return true;
}

static inline std::string asz_parent_dir(const std::string& p) {
    size_t slash = p.find_last_of('/');
    if (slash == std::string::npos) return "";
    return p.substr(0u, slash);
}

static inline std::string asz_strip_trailing_slashes(std::string s) {
    while (s.size() > 1u && s.back() == '/') s.pop_back();
    return s;
}

static inline std::string asz_basename(const std::string& p) {
    std::string s = asz_strip_trailing_slashes(p);
    size_t slash = s.find_last_of('/');
    return (slash == std::string::npos) ? s : s.substr(slash + 1u);
}

static inline uint64_t asz_stat_mtime_ns(const struct stat& st) {
#if defined(__APPLE__)
    return (uint64_t)st.st_mtimespec.tv_sec * 1000000000ULL + (uint64_t)st.st_mtimespec.tv_nsec;
#else
    return (uint64_t)st.st_mtim.tv_sec * 1000000000ULL + (uint64_t)st.st_mtim.tv_nsec;
#endif
}

static inline void asz_set_mtime_ns(const char* path, uint64_t mtime_ns) {
    if (mtime_ns == 0u) return;
    struct timeval tv[2];
    tv[0].tv_sec  = (long)(mtime_ns / 1000000000ULL);
    tv[0].tv_usec = (int)((mtime_ns % 1000000000ULL) / 1000ULL);
    tv[1] = tv[0];
    utimes(path, tv);
}

static inline void asz_set_mtime_ns_fd(int fd, uint64_t mtime_ns) {
    if (fd < 0 || mtime_ns == 0u) return;
    struct timespec ts[2];
    ts[0].tv_sec  = (time_t)(mtime_ns / 1000000000ULL);
    ts[0].tv_nsec = (long)(mtime_ns % 1000000000ULL);
    ts[1] = ts[0];
    futimens(fd, ts);
}

// シンボリックリンク辿り防止付き高速ファイル作成 (新規展開時は unlink システムコール 0 回!)
static inline int asz_open_create_safe(const char* path, mode_t mode) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, mode);
    if (fd < 0 && errno == EEXIST) {
        unlink(path);
        fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, mode);
    }
    return fd;
}

// ASZ2 パックのストリーム CRC32C 並列検証 (Header+SeekTable の CRC XOR ペイロード部の CRC)
static inline bool asz_verify_pack_stream_crc(const uint8_t* pb, size_t comp_size, uint32_t expected_crc) {
    if (comp_size < sizeof(HxArchiveHeader)) return false;
    HxArchiveHeader hdr;
    memcpy(&hdr, pb, sizeof(hdr));
    size_t htot = sizeof(hdr) + (size_t)hdr.num_blocks * sizeof(uint64_t);
    if (htot > comp_size) return false;
    uint32_t hcrc = hx_crc32c(pb, htot);
    const uint8_t* pay = pb + htot;
    size_t plen = comp_size - htot;
    uint32_t pcrc = 0u;
    if (plen >= 2u * 1024u * 1024u) {
        const size_t n_slices = 16u;
        const size_t step = (plen + n_slices - 1u) / n_slices;
        uint32_t scrcs[16] = {};
        size_t   slens[16] = {};
        uint32_t* sc_p = scrcs;
        size_t*   sl_p = slens;
        dispatch_apply(n_slices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            size_t off = i * step;
            if (off >= plen) { sl_p[i] = 0u; sc_p[i] = 0u; return; }
            size_t len = std::min(step, plen - off);
            sl_p[i] = len;
            sc_p[i] = hx_crc32c(pay + off, len);
        });
        for (size_t i = 0u; i < n_slices; ++i) {
            if (slens[i] > 0u) pcrc = hx_crc32c_combine(pcrc, scrcs[i], slens[i]);
        }
    } else {
        pcrc = hx_crc32c(pay, plen);
    }
    return (hcrc ^ pcrc) == expected_crc;
}

// 16 KiB アライン済み領域の mmap ページ解放 (大容量ファイル処理時の RSS 膨張防止)
static inline void asz_madvise_dontneed(const void* base, size_t start_off, size_t end_off) {
    static const size_t PG = 16384u; // Apple Silicon 16 KiB ページ
    size_t a0 = (start_off + PG - 1u) & ~(PG - 1u);
    size_t a1 = end_off & ~(PG - 1u);
    if (a1 > a0) {
        madvise((void*)((const uint8_t*)base + a0), a1 - a0, MADV_DONTNEED);
    }
}

// ─── 高速オープンアドレス法チャンク重複排除マップ (ヒープ断片化ゼロ・L2/SLC 常駐) ─
class AszFlatChunkMap {
    struct Slot {
        AszChunkKey key;
        uint32_t    val; // UINT32_MAX = 空スロット
        uint32_t    pad;
    };
    static_assert(sizeof(Slot) == 32u, "AszFlatChunkMap::Slot must be 32 bytes");

    Slot*  slots_ = nullptr;
    size_t cap_   = 0u;
    size_t count_ = 0u;

    static inline size_t hash_key(const AszChunkKey& k) noexcept {
        return (size_t)(k.hash_lo ^ (k.hash_hi >> 17u) ^ ((uint64_t)k.crc32c << 32u));
    }

    void alloc_table(size_t new_cap) {
        Slot* ns = (Slot*)malloc(new_cap * sizeof(Slot));
        for (size_t i = 0u; i < new_cap; ++i) ns[i].val = UINT32_MAX;
        if (slots_) {
            const size_t mask = new_cap - 1u;
            for (size_t i = 0u; i < cap_; ++i) {
                if (slots_[i].val != UINT32_MAX) {
                    size_t idx = hash_key(slots_[i].key) & mask;
                    while (ns[idx].val != UINT32_MAX) idx = (idx + 1u) & mask;
                    ns[idx] = slots_[i];
                }
            }
            free(slots_);
        }
        slots_ = ns;
        cap_   = new_cap;
    }

public:
    AszFlatChunkMap() = default;
    ~AszFlatChunkMap() { free(slots_); }
    AszFlatChunkMap(const AszFlatChunkMap&) = delete;
    AszFlatChunkMap& operator=(const AszFlatChunkMap&) = delete;

    void reserve(size_t expected) {
        size_t need = 1024u;
        size_t target = expected * 2u + 64u;
        while (need < target && need < (1ull << 24u)) need <<= 1u;
        if (need > cap_) alloc_table(need);
    }

    inline bool find(const AszChunkKey& k, uint32_t& out_val) const noexcept {
        if (!slots_) return false;
        const size_t mask = cap_ - 1u;
        size_t idx = hash_key(k) & mask;
        while (true) {
            const Slot& s = slots_[idx];
            if (s.val == UINT32_MAX) return false;
            if (s.key == k) { out_val = s.val; return true; }
            idx = (idx + 1u) & mask;
        }
    }

    inline void insert_new(const AszChunkKey& k, uint32_t val) {
        if ((count_ + 1u) * 2u > cap_) {
            alloc_table(cap_ ? (cap_ << 1u) : 1024u);
        }
        const size_t mask = cap_ - 1u;
        size_t idx = hash_key(k) & mask;
        while (slots_[idx].val != UINT32_MAX) idx = (idx + 1u) & mask;
        slots_[idx].key = k;
        slots_[idx].val = val;
        slots_[idx].pad = 0u;
        count_++;
    }
};

// 拡張子ゼロ確保ソートキー (最大 8 文字の小文字拡張子をビッグエンディアン uint64_t へ格納)
static inline uint64_t asz_ext_sort_key(const std::string& path) noexcept {
    size_t slash = path.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0u : (slash + 1u);
    size_t dot   = path.find_last_of('.');
    if (dot == std::string::npos || dot <= start || dot + 1u >= path.size()) return 0ULL;
    uint64_t key = 0ULL;
    size_t n = std::min((size_t)8u, path.size() - (dot + 1u));
    for (size_t i = 0u; i < n; ++i) {
        unsigned char c = (unsigned char)path[dot + 1u + i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        key |= ((uint64_t)c) << (56u - i * 8u);
    }
    return key;
}

static inline dispatch_queue_t asz_make_serial_q(const char* label) {
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
    return dispatch_queue_create(label, attr);
}

// ─── 永続ネイティブ I/O スレッドプール (ワーカー別セマフォによる精密起床・サンダリングハード完全ゼロ!) ─
class AszIoPool {
    std::vector<std::thread>          workers_;
    std::vector<dispatch_semaphore_t> wake_sems_;
    dispatch_semaphore_t              done_sem_  = nil;
    std::function<void(size_t)>       task_;
    std::atomic<size_t>               remaining_{0u};
    std::atomic<bool>                 stop_{false};

    void worker_loop(size_t id, dispatch_semaphore_t my_sem) {
        while (true) {
            dispatch_semaphore_wait(my_sem, DISPATCH_TIME_FOREVER);
            if (stop_.load(std::memory_order_acquire)) return;
            task_(id);
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                dispatch_semaphore_signal(done_sem_);
            }
        }
    }

public:
    AszIoPool() {
        done_sem_ = dispatch_semaphore_create(0);
    }
    ~AszIoPool() {
        stop_.store(true, std::memory_order_release);
        for (dispatch_semaphore_t s : wake_sems_) dispatch_semaphore_signal(s);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }
    AszIoPool(const AszIoPool&) = delete;
    AszIoPool& operator=(const AszIoPool&) = delete;

    template <typename Fn>
    void run(size_t n_threads, Fn&& fn) {
        if (n_threads <= 1u) { fn(0u); return; }
        const size_t need_extra = n_threads - 1u;
        if (workers_.size() < need_extra) {
            wake_sems_.reserve(need_extra);
            workers_.reserve(need_extra);
            while (workers_.size() < need_extra) {
                size_t wid = workers_.size();
                dispatch_semaphore_t sem = dispatch_semaphore_create(0);
                wake_sems_.push_back(sem);
                workers_.emplace_back(&AszIoPool::worker_loop, this, wid, sem);
            }
        }
        task_ = [&fn](size_t wid) { fn(wid + 1u); };
        remaining_.store(need_extra, std::memory_order_release);
        for (size_t i = 0u; i < need_extra; ++i) {
            dispatch_semaphore_signal(wake_sems_[i]);
        }
        fn(0u);
        dispatch_semaphore_wait(done_sem_, DISPATCH_TIME_FOREVER);
        task_ = nullptr;
    }
};

// ─── 16 KiB アライン非同期リング書出器 (半二重 NVMe 調停 + 64 MiB バースト + ゼロコピー直出力!) ──
class AszAlignedWriter {
    static const size_t N_SLOTS = 3u;
    static const size_t ALIGN   = 16384u;

    int                  fd_             = -1;
    size_t               buf_cap_        = 0u;
    bool                 use_nocache_    = false;
    bool                 flushed_any_    = false;
    uint64_t             prealloc_queued_ = 0u;
    uint8_t*             slots_[N_SLOTS] = {};
    size_t               cur_slot_    = 0u;
    size_t               cur_used_    = 0u;
    uint64_t             total_written_ = 0u;
    std::atomic<bool>    failed_{false};
    std::mutex*          nvme_mtx_    = nullptr;
    dispatch_queue_t     disk_q_      = nil;
    dispatch_semaphore_t slot_sem_    = nil;
    dispatch_group_t     disk_grp_    = nil;

    bool ensure_slot(size_t s) {
        if (slots_[s]) return true;
        void* p = nullptr;
        if (posix_memalign(&p, ALIGN, buf_cap_) != 0 || !p) return false;
        slots_[s] = (uint8_t*)p;
        return true;
    }

    static bool pwrite_all_fd(int fd, const void* buf, size_t len, off_t off) {
        const uint8_t* p = (const uint8_t*)buf;
        size_t done = 0u;
        while (done < len) {
            ssize_t w = pwrite(fd, p + done, len - done, off + (off_t)done);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += (size_t)w;
        }
        return true;
    }

    bool flush_cur_async() {
        const size_t nbytes = cur_used_;
        if (nbytes == 0u) return true;
        uint8_t* ptr = slots_[cur_slot_];
        int fd_local = fd_;
        std::atomic<bool>* fail_p = &failed_;
        std::mutex* nm            = nvme_mtx_;
        dispatch_semaphore_t sem  = slot_sem_;
        dispatch_group_t     grp  = disk_grp_;

        flushed_any_ = true;
        dispatch_group_enter(grp);
        dispatch_async(disk_q_, ^{
            if (!fail_p->load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk;
                if (nm) lk = std::unique_lock<std::mutex>(*nm);
                if (!hx_write_all_fd(fd_local, ptr, nbytes)) {
                    fail_p->store(true, std::memory_order_release);
                }
            }
            dispatch_semaphore_signal(sem);
            dispatch_group_leave(grp);
        });

        dispatch_semaphore_wait(slot_sem_, DISPATCH_TIME_FOREVER);
        cur_slot_ = (cur_slot_ + 1u) % N_SLOTS;
        cur_used_ = 0u;
        if (failed_.load(std::memory_order_acquire)) return false;
        return ensure_slot(cur_slot_);
    }

public:
    AszAlignedWriter() = default;
    ~AszAlignedWriter() {
        abort_and_close();
        for (size_t i = 0u; i < N_SLOTS; ++i) { free(slots_[i]); slots_[i] = nullptr; }
    }
    AszAlignedWriter(const AszAlignedWriter&) = delete;
    AszAlignedWriter& operator=(const AszAlignedWriter&) = delete;

    void set_nvme_mutex(std::mutex* m) noexcept { nvme_mtx_ = m; }
    bool is_open() const noexcept { return fd_ >= 0; }

    // Phase 0 走査直後に大容量 (>= 512 MiB) を検知した瞬間に早期オープンし F_PREALLOCATE を並列先行実行!
    bool open_early_nocache(const std::string& path) {
        if (fd_ >= 0) return true;
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) return false;
        buf_cap_     = 52u * 1024u * 1024u;
        use_nocache_ = true;
#if defined(__APPLE__) && defined(F_NOCACHE)
        (void)fcntl(fd_, F_NOCACHE, 1);
#endif
        disk_q_          = asz_make_serial_q("aplz.arch.disk");
        slot_sem_        = dispatch_semaphore_create((long)(N_SLOTS - 1u));
        disk_grp_        = dispatch_group_create();
        cur_slot_        = 0u;
        cur_used_        = 0u;
        flushed_any_     = false;
        total_written_   = 0u;
        prealloc_queued_ = 0u;
        failed_.store(false, std::memory_order_relaxed);
        return ensure_slot(0u);
    }

    void preallocate_to_async(uint64_t target_bytes) {
#if defined(__APPLE__) && defined(F_PREALLOCATE)
        if (fd_ < 0 || !use_nocache_) return;
        const uint64_t aligned_target = target_bytes & ~(uint64_t)(16ull * 1024ull * 1024ull - 1ull);
        if (aligned_target <= prealloc_queued_ + 128ull * 1024ull * 1024ull) return;
        const uint64_t add_len = aligned_target - prealloc_queued_;
        prealloc_queued_ = aligned_target;
        int fd_local = fd_;
        std::mutex* nm = nvme_mtx_;
        dispatch_group_t grp = disk_grp_;
        dispatch_group_enter(grp);
        dispatch_async(disk_q_, ^{
            std::unique_lock<std::mutex> lk;
            if (nm) lk = std::unique_lock<std::mutex>(*nm);
            fstore_t fst = {};
            fst.fst_flags   = F_ALLOCATEALL;
            fst.fst_posmode = F_PEOFPOSMODE;
            fst.fst_offset  = 0;
            fst.fst_length  = (off_t)add_len;
            (void)fcntl(fd_local, F_PREALLOCATE, &fst);
            dispatch_group_leave(grp);
        });
#else
        (void)target_bytes;
#endif
    }

    bool open_file(const std::string& path, uint64_t est_raw_bytes) {
        if (fd_ >= 0) {
            // Phase 0 直後に早期オープン済み: 不足分の事前確保のみ追加発行!
            preallocate_to_async(est_raw_bytes / 2ull);
            return true;
        }
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) return false;

        if (est_raw_bytes >= 512ull * 1024ull * 1024ull) {
            buf_cap_     = 64u * 1024u * 1024u;
            use_nocache_ = true;
#if defined(__APPLE__) && defined(F_NOCACHE)
            (void)fcntl(fd_, F_NOCACHE, 1);
#endif
        } else if (est_raw_bytes >= 16ull * 1024ull * 1024ull) {
            buf_cap_     = 24u * 1024u * 1024u;
            use_nocache_ = false;
        } else {
            size_t want = (size_t)std::min((uint64_t)(1024u * 1024u), est_raw_bytes + 65536ull);
            buf_cap_     = std::max((size_t)65536u, (want + ALIGN - 1u) & ~(ALIGN - 1u));
            use_nocache_ = false;
        }

        disk_q_          = asz_make_serial_q("aplz.arch.disk");
        slot_sem_        = dispatch_semaphore_create((long)(N_SLOTS - 1u));
        disk_grp_        = dispatch_group_create();
        cur_slot_        = 0u;
        cur_used_        = 0u;
        flushed_any_     = false;
        total_written_   = 0u;
        prealloc_queued_ = 0u;
        failed_.store(false, std::memory_order_relaxed);
        if (!ensure_slot(0u)) return false;

        if (use_nocache_) {
            preallocate_to_async(est_raw_bytes / 2ull);
        }
        return true;
    }

    // ゼロコピー直出力 API: 現在スロットに max_bytes 以上の空きがあれば直接書込先ポインタを返す!
    uint8_t* reserve_direct(size_t max_bytes) {
        if (failed_.load(std::memory_order_acquire)) return nullptr;
        if (max_bytes > 0u && buf_cap_ - cur_used_ >= max_bytes) {
            return slots_[cur_slot_] + cur_used_;
        }
        return nullptr;
    }

    bool commit_direct(size_t actual_bytes) {
        if (failed_.load(std::memory_order_acquire)) return false;
        cur_used_      += actual_bytes;
        total_written_ += actual_bytes;
        if (cur_used_ == buf_cap_) {
            return flush_cur_async();
        }
        return true;
    }

    bool append(const uint8_t* data, size_t len) {
        if (len == 0u) return true;
        if (failed_.load(std::memory_order_acquire)) return false;
        while (len > 0u) {
            size_t space = buf_cap_ - cur_used_;
            size_t take  = std::min(len, space);
            memcpy(slots_[cur_slot_] + cur_used_, data, take);
            cur_used_      += take;
            data           += take;
            len            -= take;
            total_written_ += take;
            if (cur_used_ == buf_cap_) {
                if (!flush_cur_async()) return false;
            }
        }
        return true;
    }

    bool finalize(const AszFileHeader& fhdr) {
        if (fd_ < 0) return false;
        if (failed_.load(std::memory_order_acquire)) { abort_and_close(); return false; }

        bool ok = true;
        dispatch_group_wait(disk_grp_, DISPATCH_TIME_FOREVER);
        if (failed_.load(std::memory_order_acquire)) ok = false;
        if (!flushed_any_) {
            // 小〜中アーカイブ: 全データがスロット 0 上にあるためヘッダ直接書換 → 1 回 write で完結!
            if (ok && cur_used_ < sizeof(fhdr)) ok = false;
            if (ok) {
                memcpy(slots_[cur_slot_], &fhdr, sizeof(fhdr));
                ok = hx_write_all_fd(fd_, slots_[cur_slot_], cur_used_);
            }
        } else {
            if (ok && cur_used_ > 0u) {
                size_t done = 0u;
#if defined(__APPLE__) && defined(F_NOCACHE)
                if (use_nocache_) {
                    size_t aligned_len = cur_used_ & ~(ALIGN - 1u);
                    if (aligned_len > 0u) {
                        ok = hx_write_all_fd(fd_, slots_[cur_slot_], aligned_len);
                        done = aligned_len;
                    }
                    if (ok && done < cur_used_) {
                        (void)fcntl(fd_, F_NOCACHE, 0);
                        use_nocache_ = false;
                    }
                }
#endif
                if (ok && done < cur_used_) {
                    ok = hx_write_all_fd(fd_, slots_[cur_slot_] + done, cur_used_ - done);
                }
            }
            if (ok) {
#if defined(__APPLE__) && defined(F_NOCACHE)
                if (use_nocache_) {
                    (void)fcntl(fd_, F_NOCACHE, 0);
                    use_nocache_ = false;
                }
#endif
                ok = pwrite_all_fd(fd_, &fhdr, sizeof(fhdr), 0);
            }
        }
        int cfd = fd_;
        fd_ = -1;
        if (close(cfd) != 0) ok = false;
        return ok;
    }

    void abort_and_close() {
        if (disk_grp_) {
            dispatch_group_wait(disk_grp_, DISPATCH_TIME_FOREVER);
        }
        if (fd_ >= 0) {
            close(fd_);
            fd_ = -1;
        }
    }
};

// ─── バイト予算制 Pack LRU キャッシュ (最大 16 スロット / 160 MiB 上限・未初期化 HxRawBuf でゼロ初期化排除) ─
struct AszPackLruCache {
    static const int    MAX_SLOTS    = 16;
    static const size_t BUDGET_BYTES = 160ull * 1024ull * 1024ull;
    struct Slot {
        uint32_t pack_id = UINT32_MAX;
        uint64_t lru_ts  = 0u;
        HxRawBuf buf;
        size_t   len     = 0u;
        const uint8_t* data() const noexcept { return buf.data(); }
        size_t         size() const noexcept { return len; }
    };
    Slot     slots[MAX_SLOTS];
    uint64_t clock      = 0u;
    size_t   used_bytes = 0u;

    const Slot* find(uint32_t pid) noexcept {
        for (int k = 0; k < MAX_SLOTS; ++k) {
            if (slots[k].pack_id == pid) {
                slots[k].lru_ts = ++clock;
                return &slots[k];
            }
        }
        return nullptr;
    }

    bool contains(uint32_t pid) const noexcept {
        for (int k = 0; k < MAX_SLOTS; ++k) {
            if (slots[k].pack_id == pid) return true;
        }
        return false;
    }

    bool needs_eviction(size_t incoming_bytes) const noexcept {
        if (used_bytes + incoming_bytes > BUDGET_BYTES) return true;
        for (int k = 0; k < MAX_SLOTS; ++k) {
            if (slots[k].pack_id == UINT32_MAX) return false;
        }
        return true;
    }

    int prepare_slot(size_t incoming_bytes) {
        while (used_bytes + incoming_bytes > BUDGET_BYTES) {
            int lru = -1;
            for (int k = 0; k < MAX_SLOTS; ++k) {
                if (slots[k].pack_id != UINT32_MAX &&
                    (lru < 0 || slots[k].lru_ts < slots[lru].lru_ts)) {
                    lru = k;
                }
            }
            if (lru < 0) break;
            used_bytes -= slots[lru].len;
            slots[lru].pack_id = UINT32_MAX;
            slots[lru].lru_ts  = 0u;
            slots[lru].len     = 0u;
            slots[lru].buf     = HxRawBuf(); // OS へ実メモリ返却
        }
        int victim = 0;
        for (int k = 0; k < MAX_SLOTS; ++k) {
            if (slots[k].pack_id == UINT32_MAX) return k;
            if (slots[k].lru_ts < slots[victim].lru_ts) victim = k;
        }
        used_bytes -= slots[victim].len;
        slots[victim].pack_id = UINT32_MAX;
        slots[victim].lru_ts  = 0u;
        slots[victim].len     = 0u;
        return victim;
    }

    void commit_slot(int idx, uint32_t pid, size_t actual_len) noexcept {
        slots[idx].pack_id = pid;
        slots[idx].lru_ts  = ++clock;
        slots[idx].len     = actual_len;
        used_bytes += actual_len;
    }
};

// ─── Phase 3 `.asz` アーカイバクラス ────────────────────────────────────────────
class AszArchiver {
    static void maybe_warmup_gpu_decode(HeteroEngine& eng, const AszParsedDir& dir) {
        if (dir.dhdr.total_raw_bytes < 128ull * 1024ull * 1024ull) return;
        uint32_t max_pk = 0u;
        for (const auto& pk : dir.packs) {
            if (pk.raw_size > max_pk) max_pk = pk.raw_size;
        }
        // 大型パック (>= 64 MiB, 例: --no-dedup 256 MiB ストリーム) のみ GPU デコードを非同期起動 (3.2 ms で 10〜12 GB/s!)
        if (max_pk >= 64u * 1024u * 1024u) {
            eng.warmup_gpu_decode_async();
        }
    }

public:
    HeteroEngine eng;
    std::string  last_error;

    bool init(const char* shader_dir, bool eager_gpu = false) {
        return eng.init(shader_dir, eager_gpu);
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 1. アーカイブ作成 (`asz c`)
    // ═══════════════════════════════════════════════════════════════════════════
    bool create(
        const std::vector<std::string>& inputs,
        const std::string&              out_asz_path,
        const AszCreateOptions&         opts,
        AszCreateStats*                 out_stats = nullptr
    ) {
        last_error.clear();
        CFTimeInterval t0 = CACurrentMediaTime();
        if (inputs.empty()) { last_error = "No input files or directories specified"; return false; }

        struct ScanItem {
            std::string src_path;
            std::string rel_path;
            std::string name;           // 親ディレクトリ内ベース名 (小ファイルの openat に使用)
            std::string target;
            uint64_t    raw_size        = 0u;
            uint64_t    mtime_ns        = 0u;
            uint32_t    dir_id          = UINT32_MAX;
            uint16_t    mode            = 0644u;
            uint8_t     entry_type      = ASZ_ENTRY_FILE;
            uint8_t     solid_class     = ASZ_CLASS_BINARY;
            uint32_t    entry_idx       = 0u;
        };

        dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        AszIoPool  io_pool;
        AszIoPool* io_pool_p = &io_pool;

        // 出力ファイル (.tmp 経由でアトミック置換) — NVMe 半二重調停ミューテックスで 4+ GB/s バースト書出!
        std::string tmp_path = out_asz_path + ".tmp";
        std::mutex  nvme_mtx;
        std::mutex* nvme_mtx_p = &nvme_mtx;
        AszAlignedWriter writer;
        writer.set_nvme_mutex(nvme_mtx_p);
        AszAlignedWriter* writer_p = &writer;
        bool committed_out = false;
        struct EarlyTmpGuard {
            AszAlignedWriter*  w;
            const std::string* p;
            bool*              done;
            ~EarlyTmpGuard() {
                if (!*done && w->is_open()) {
                    w->abort_and_close();
                    unlink(p->c_str());
                }
            }
        } early_tmp_guard{ &writer, &tmp_path, &committed_out };

        // ── Phase 0: 24 ワーカー getattrlistbulk 超高速ディレクトリ走査 (~27 ms!) ─
        // macOS APFS の getattrlistbulk(2) で fstatat シスコールを完全根絶し、走査完了直後 (t~27ms) に
        // 総サイズ確定 → 1-shot F_PREALLOCATE を Phase A (48 ワーカー小ファイル読込) の裏で完全並列実行!
        struct DirJob { std::string src_dir; std::string rel_prefix; };
        std::vector<DirJob>      dir_stack;
        std::vector<std::string> scan_dirs;
        std::vector<ScanItem>    items;

        static const size_t WALK_WORKERS = 24u;

        auto make_root_item = [&](const std::string& src, const std::string& rel) -> bool {
            struct stat st;
            if (lstat(src.c_str(), &st) != 0) {
                last_error = "Cannot stat input: " + src;
                return false;
            }
            if (!asz_is_safe_rel_path(rel)) {
                last_error = "Unsafe relative path: " + rel;
                return false;
            }
            ScanItem it;
            it.src_path = src;
            it.rel_path = rel;
            it.mtime_ns = asz_stat_mtime_ns(st);
            it.mode     = (uint16_t)(st.st_mode & 07777u);
            if (S_ISLNK(st.st_mode)) {
                char buf[4096];
                ssize_t n = readlink(src.c_str(), buf, sizeof(buf) - 1u);
                if (n < 0) { last_error = "readlink failed: " + src; return false; }
                buf[n] = '\0';
                it.entry_type = ASZ_ENTRY_SYMLINK;
                it.target     = std::string(buf, (size_t)n);
                items.push_back(std::move(it));
            } else if (S_ISDIR(st.st_mode)) {
                it.entry_type = ASZ_ENTRY_DIR;
                items.push_back(std::move(it));
                dir_stack.push_back({ src, rel });
            } else if (S_ISREG(st.st_mode)) {
                it.entry_type  = ASZ_ENTRY_FILE;
                it.raw_size    = (uint64_t)st.st_size;
                it.solid_class = asz_classify_file(rel, nullptr, 0u);
                items.push_back(std::move(it));
            }
            return true;
        };

        for (const std::string& raw_in : inputs) {
            std::string clean = asz_strip_trailing_slashes(raw_in);
            std::string base  = asz_basename(clean);
            if (base.empty() || base == "." || base == "..") {
                struct stat st;
                if (lstat(clean.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
                    last_error = "Cannot open dir: " + clean;
                    return false;
                }
                dir_stack.push_back({ clean, "" });
            } else {
                if (!make_root_item(clean, base)) return false;
            }
        }

        if (!dir_stack.empty()) {
            std::mutex              q_mtx;
            std::condition_variable q_cv;
            std::mutex              out_mtx;
            int                     active_dirs = 0;
            bool                    walk_failed = false;
            std::string             walk_err;
            std::atomic<uint64_t>   walk_raw_bytes{0u};

            auto* q_mtx_p   = &q_mtx;
            auto* q_cv_p    = &q_cv;
            auto* out_mtx_p = &out_mtx;
            auto* stack_p   = &dir_stack;
            auto* sdirs_p   = &scan_dirs;
            auto* items_p   = &items;
            auto* active_p  = &active_dirs;
            auto* wfail_p   = &walk_failed;
            auto* werr_p    = &walk_err;
            auto* wrb_p     = &walk_raw_bytes;

            io_pool.run(WALK_WORKERS, [&](size_t /*w*/) {
                std::vector<ScanItem> local_items;
                std::vector<DirJob>   local_dirs;
#if defined(__APPLE__)
                std::vector<uint8_t>  attrbuf(64u * 1024u);
                struct attrlist al = {};
                al.bitmapcount = ATTR_BIT_MAP_COUNT;
                al.commonattr  = ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_ERROR
                               | ATTR_CMN_OBJTYPE | ATTR_CMN_MODTIME | ATTR_CMN_ACCESSMASK;
                al.fileattr    = ATTR_FILE_DATALENGTH;
#endif
                uint64_t local_raw_bytes = 0u;

                while (true) {
                    DirJob job;
                    {
                        std::unique_lock<std::mutex> lk(*q_mtx_p);
                        q_cv_p->wait(lk, [&]() {
                            return *wfail_p || !stack_p->empty() || *active_p == 0;
                        });
                        if (*wfail_p || (stack_p->empty() && *active_p == 0)) break;
                        job = std::move(stack_p->back());
                        stack_p->pop_back();
                        (*active_p)++;
                    }

                    int dfd = open(job.src_dir.c_str(), O_RDONLY | O_DIRECTORY);
                    if (dfd < 0) {
                        std::lock_guard<std::mutex> lk(*q_mtx_p);
                        if (!*wfail_p) { *wfail_p = true; *werr_p = "Cannot open dir: " + job.src_dir; }
                        (*active_p)--;
                        q_cv_p->notify_all();
                        break;
                    }

                    uint32_t my_dir_id = UINT32_MAX;
                    local_dirs.clear();
                    bool local_err = false;
                    std::string local_err_msg;

                    auto emit_entry = [&](const char* nm, uint8_t etype, uint64_t sz, uint64_t mtime_ns, uint16_t mode) {
                        if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) return;
                        std::string rel = job.rel_prefix.empty() ? std::string(nm) : (job.rel_prefix + "/" + nm);
                        if (!asz_is_safe_rel_path(rel)) {
                            local_err = true;
                            local_err_msg = "Unsafe relative path: " + rel;
                            return;
                        }
                        ScanItem it;
                        it.rel_path = std::move(rel);
                        it.mtime_ns = mtime_ns;
                        it.mode     = mode;
                        if (etype == ASZ_ENTRY_SYMLINK) {
                            char buf[4096];
                            ssize_t n = readlinkat(dfd, nm, buf, sizeof(buf) - 1u);
                            if (n < 0) {
                                local_err = true;
                                local_err_msg = "readlink failed: " + job.src_dir + "/" + nm;
                                return;
                            }
                            buf[n] = '\0';
                            it.entry_type = ASZ_ENTRY_SYMLINK;
                            it.target     = std::string(buf, (size_t)n);
                            local_items.push_back(std::move(it));
                        } else if (etype == ASZ_ENTRY_DIR) {
                            it.entry_type = ASZ_ENTRY_DIR;
                            local_dirs.push_back({ job.src_dir + "/" + nm, it.rel_path });
                            local_items.push_back(std::move(it));
                        } else if (etype == ASZ_ENTRY_FILE) {
                            it.entry_type  = ASZ_ENTRY_FILE;
                            it.raw_size    = sz;
                            it.solid_class = asz_classify_file(it.rel_path, nullptr, 0u);
                            local_raw_bytes += sz;
                            if (sz > 0u && sz < ASZ_SMALL_FILE_THRESH) {
                                if (my_dir_id == UINT32_MAX) {
                                    std::lock_guard<std::mutex> olk(*out_mtx_p);
                                    my_dir_id = (uint32_t)sdirs_p->size();
                                    sdirs_p->push_back(job.src_dir);
                                }
                                it.dir_id = my_dir_id;
                                it.name   = nm;
                            } else if (sz >= ASZ_SMALL_FILE_THRESH) {
                                it.src_path = job.src_dir + "/" + nm;
                            }
                            local_items.push_back(std::move(it));
                        }
                    };

                    bool used_bulk = false;
#if defined(__APPLE__)
                    {
                        bool fallback = false;
                        while (!local_err) {
                            int cnt = getattrlistbulk(dfd, (void*)&al, attrbuf.data(), attrbuf.size(), 0);
                            if (cnt == 0) { used_bulk = true; break; }
                            if (cnt < 0) {
                                if (errno == EINTR) continue;
                                if (!used_bulk && (errno == ENOTSUP || errno == EINVAL)) { fallback = true; break; }
                                local_err = true;
                                local_err_msg = "Cannot read dir: " + job.src_dir;
                                break;
                            }
                            used_bulk = true;
                            const uint8_t* p = attrbuf.data();
                            for (int i = 0; i < cnt && !local_err; ++i) {
                                uint32_t elen = *(const uint32_t*)p;
                                const uint8_t* cur = p + 4u;
                                attribute_set_t ret = *(const attribute_set_t*)cur;
                                cur += sizeof(attribute_set_t);
                                const char* nm = "";
                                if (ret.commonattr & ATTR_CMN_NAME) {
                                    attrreference_t ar = *(const attrreference_t*)cur;
                                    nm = (const char*)(cur + ar.attr_dataoffset);
                                    cur += sizeof(attrreference_t);
                                }
                                if (ret.commonattr & ATTR_CMN_ERROR) {
                                    uint32_t eerr = *(const uint32_t*)cur;
                                    cur += sizeof(uint32_t);
                                    if (eerr != 0u) {
                                        local_err = true;
                                        local_err_msg = "Cannot stat input: " + job.src_dir + "/" + nm;
                                        break;
                                    }
                                }
                                fsobj_type_t otype = VNON;
                                if (ret.commonattr & ATTR_CMN_OBJTYPE) {
                                    otype = *(const fsobj_type_t*)cur;
                                    cur += sizeof(fsobj_type_t);
                                }
                                uint64_t mtime_ns = 0u;
                                if (ret.commonattr & ATTR_CMN_MODTIME) {
                                    struct timespec mt = *(const struct timespec*)cur;
                                    cur += sizeof(struct timespec);
                                    mtime_ns = (uint64_t)mt.tv_sec * 1000000000ULL + (uint64_t)mt.tv_nsec;
                                }
                                uint16_t mode = 0644u;
                                if (ret.commonattr & ATTR_CMN_ACCESSMASK) {
                                    uint32_t am = *(const uint32_t*)cur;
                                    cur += sizeof(uint32_t);
                                    mode = (uint16_t)(am & 07777u);
                                }
                                uint64_t dlen = 0u;
                                if (ret.fileattr & ATTR_FILE_DATALENGTH) {
                                    dlen = (uint64_t)(*(const off_t*)cur);
                                }
                                if (otype == VLNK)      emit_entry(nm, ASZ_ENTRY_SYMLINK, 0u,   mtime_ns, mode);
                                else if (otype == VDIR) emit_entry(nm, ASZ_ENTRY_DIR,     0u,   mtime_ns, mode);
                                else if (otype == VREG) emit_entry(nm, ASZ_ENTRY_FILE,    dlen, mtime_ns, mode);
                                p += elen;
                            }
                        }
                        if (!fallback) close(dfd);
                        else used_bulk = false;
                    }
#endif
                    if (!used_bulk && !local_err) {
                        DIR* d = fdopendir(dfd);
                        if (!d) {
                            close(dfd);
                            local_err = true;
                            local_err_msg = "Cannot open dir: " + job.src_dir;
                        } else {
                            while (struct dirent* de = readdir(d)) {
                                const char* nm = de->d_name;
                                if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
                                struct stat st;
                                if (fstatat(dfd, nm, &st, AT_SYMLINK_NOFOLLOW) != 0) {
                                    local_err = true;
                                    local_err_msg = "Cannot stat input: " + job.src_dir + "/" + nm;
                                    break;
                                }
                                uint64_t mt = asz_stat_mtime_ns(st);
                                uint16_t md = (uint16_t)(st.st_mode & 07777u);
                                if (S_ISLNK(st.st_mode))      emit_entry(nm, ASZ_ENTRY_SYMLINK, 0u,               mt, md);
                                else if (S_ISDIR(st.st_mode)) emit_entry(nm, ASZ_ENTRY_DIR,     0u,               mt, md);
                                else if (S_ISREG(st.st_mode)) emit_entry(nm, ASZ_ENTRY_FILE,    (uint64_t)st.st_size, mt, md);
                                if (local_err) break;
                            }
                            closedir(d);
                        }
                    }

                    {
                        std::lock_guard<std::mutex> lk(*q_mtx_p);
                        if (local_err && !*wfail_p) {
                            *wfail_p = true;
                            *werr_p  = std::move(local_err_msg);
                        }
                        if (!*wfail_p) {
                            for (auto& dj : local_dirs) stack_p->push_back(std::move(dj));
                        }
                        (*active_p)--;
                        q_cv_p->notify_all();
                    }
                }
                if (local_raw_bytes > 0u) wrb_p->fetch_add(local_raw_bytes, std::memory_order_relaxed);
                if (!local_items.empty()) {
                    std::lock_guard<std::mutex> olk(*out_mtx_p);
                    items_p->insert(items_p->end(),
                                    std::make_move_iterator(local_items.begin()),
                                    std::make_move_iterator(local_items.end()));
                }
            });

            if (walk_failed) {
                last_error = walk_err;
                return false;
            }
            // Phase 0 完了直後 (t~27ms, ソート・プローブ・Phase A 小ファイル読込より前!) に 1-shot F_PREALLOCATE 先行起動!
            const uint64_t est_walk = walk_raw_bytes.load(std::memory_order_relaxed);
            if (est_walk >= 512ull * 1024ull * 1024ull) {
                if (writer.open_early_nocache(tmp_path)) {
                    writer.preallocate_to_async(est_walk / 2ull);
                }
            }
        }

        // 決定論的インデックスソート & 重複パス検証 (O(N log N) の巨大 ScanItem スワップを排除!)
        if (items.size() > 1u) {
            std::vector<uint32_t> ord(items.size());
            for (size_t i = 0u; i < items.size(); ++i) ord[i] = (uint32_t)i;
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return items[a].rel_path < items[b].rel_path;
            });
            std::vector<ScanItem> sorted_items;
            sorted_items.reserve(items.size());
            for (uint32_t idx : ord) sorted_items.push_back(std::move(items[idx]));
            items.swap(sorted_items);
        }
        for (size_t i = 1u; i < items.size(); ++i) {
            if (items[i].rel_path == items[i - 1u].rel_path) {
                last_error = "Duplicate archive path: " + items[i].rel_path;
                return false;
            }
        }

        // 拡張子未確定 (ASZ_CLASS_BINARY) の大ファイル (>= 64 KiB) のみ先頭 256B を並列マジック判定
        // (小ファイル < 64 KiB は Phase A の 1 パス読込内でメモリ上判定するため二重 open ゼロ!)
        {
            std::vector<uint32_t> need_probe;
            for (size_t i = 0u; i < items.size(); ++i) {
                if (items[i].entry_type == ASZ_ENTRY_FILE &&
                    items[i].raw_size >= ASZ_SMALL_FILE_THRESH &&
                    items[i].solid_class == ASZ_CLASS_BINARY) {
                    need_probe.push_back((uint32_t)i);
                }
            }
            if (!need_probe.empty()) {
                ScanItem* items_p = items.data();
                const uint32_t* np_p = need_probe.data();
                std::atomic<int> first_err{-1};
                std::atomic<int>* first_err_p = &first_err;
                dispatch_apply(need_probe.size(), par_q, ^(size_t k) {
                    uint32_t idx = np_p[k];
                    ScanItem& it = items_p[idx];
                    uint8_t head[256];
                    int fd = open(it.src_path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        int expected = -1;
                        first_err_p->compare_exchange_strong(expected, (int)idx);
                        return;
                    }
                    ssize_t got = read(fd, head, std::min((size_t)it.raw_size, sizeof(head)));
                    close(fd);
                    if (got > 0) {
                        it.solid_class = asz_classify_file(it.rel_path, head, (size_t)got);
                    }
                });
                int err_idx = first_err.load();
                if (err_idx >= 0) {
                    last_error = "Cannot open file: " + items[(size_t)err_idx].src_path;
                    return false;
                }
            }
        }

        AszCreateStats stats;
        uint64_t total_raw = 0u;
        for (size_t i = 0u; i < items.size(); ++i) {
            items[i].entry_idx = (uint32_t)i;
            if (items[i].entry_type == ASZ_ENTRY_FILE) {
                total_raw += items[i].raw_size;
                stats.num_files++;
            } else if (items[i].entry_type == ASZ_ENTRY_DIR) {
                stats.num_dirs++;
            } else {
                stats.num_symlinks++;
            }
        }
        stats.total_raw_bytes = total_raw;

        // 出力ファイル (.tmp 経由でアトミック置換, Phase 0 で早期オープン済みなら不足分の事前確保のみ追加!)
        if (!writer.open_file(tmp_path, total_raw)) {
            last_error = "Cannot create output file: " + tmp_path;
            return false;
        }

        // バイト予算ベース非同期パック流量制御 (4 MiB Solid Pack 群は待ちゼロで全投入、16 MiB Large Pack は最大 6 本 = 96 MiB!)
        struct PackFlow {
            uint64_t                max_bytes = 80ull * 1024ull * 1024ull;
            uint32_t                max_packs = 48u;
            std::mutex              mtx;
            std::condition_variable cv;
            uint64_t                bytes = 0u;
            uint32_t                packs = 0u;
            void acquire(uint32_t raw_len) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() {
                    return packs == 0u || (packs < max_packs && bytes + raw_len <= max_bytes);
                });
                bytes += raw_len;
                packs++;
            }
            void release(uint32_t raw_len) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    bytes -= raw_len;
                    packs--;
                }
                cv.notify_one();
            }
        };
        PackFlow  pflow;
        PackFlow* pflow_p = &pflow;

        dispatch_queue_t pack_q   = asz_make_serial_q("aplz.arch.pack");
        dispatch_group_t pack_grp = dispatch_group_create();

        struct PackWriterState {
            uint64_t          file_cursor = sizeof(AszFileHeader);
            HxRawBuf          pack_out_buf; // pack_q 専用再利用バッファ (<= 32.5 MiB, ゼロ初期化 & シークゼロ!)
            std::atomic<bool> failed{false};
        };
        PackWriterState  pw;
        PackWriterState* pw_p = &pw;

        auto abort_out = [&]() -> bool {
            dispatch_group_wait(pack_grp, DISPATCH_TIME_FOREVER);
            writer.abort_and_close();
            unlink(tmp_path.c_str());
            return false;
        };

        AszFileHeader fhdr = {};
        if (!writer.append((const uint8_t*)&fhdr, sizeof(fhdr))) { last_error = "Header write failed"; return abort_out(); }

        std::vector<AszPackDesc>   packs;
        std::vector<AszChunkDesc>  chunks;
        std::vector<AszEntryDesc>  entries(items.size());
        std::vector<AszExtentDesc> extents;
        std::string                str_pool;

        // --no-dedup 大スライス向け遅延 CRC 反映テーブル (pack_q 専用)
        struct DeferredCrc { uint32_t chunk_id; uint32_t entry_idx; uint32_t slice_len; uint32_t crc; };
        std::vector<DeferredCrc> deferred_crcs;

        // Entry 基本メタデータ設定
        for (size_t i = 0u; i < items.size(); ++i) {
            const ScanItem& it = items[i];
            AszEntryDesc& e = entries[i];
            memset(&e, 0, sizeof(e));
            e.raw_size    = it.raw_size;
            e.mtime_ns    = it.mtime_ns;
            e.path_off    = (uint32_t)str_pool.size();
            e.path_len    = (uint32_t)it.rel_path.size();
            str_pool.append(it.rel_path);
            if (!it.target.empty()) {
                e.target_off = (uint32_t)str_pool.size();
                e.target_len = (uint32_t)it.target.size();
                str_pool.append(it.target);
            }
            e.mode        = it.mode;
            e.entry_type  = it.entry_type;
            e.solid_class = it.solid_class;
            e.file_crc32c = hx_crc32c((const uint8_t*)"", 0u);
        }

        // 128-bit + 32-bit CRC コンテンツ重複排除テーブル (フラットオープンアドレス法)
        AszFlatChunkMap chunk_map;
        if (opts.enable_dedup) {
            chunk_map.reserve(std::min((size_t)262144u, (size_t)(total_raw / 49152u) + 1024u));
        }

        // 非同期パック用再利用バッファプール (RSS 膨張を抑えつつ vm_allocate フォルトを最小化: Large は最大 2 本 = 64 MiB!)
        struct PackBufPool {
            std::mutex mtx;
            std::vector<std::shared_ptr<HxRawBuf>> free_small; // 4 MiB Solid 用
            std::vector<std::shared_ptr<HxRawBuf>> free_large; // 32 MiB Large 用

            std::shared_ptr<HxRawBuf> acquire(size_t need, bool is_solid) {
                std::shared_ptr<HxRawBuf> b;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    auto& vec = is_solid ? free_small : free_large;
                    if (!vec.empty()) {
                        b = std::move(vec.back());
                        vec.pop_back();
                    }
                }
                if (!b) b = std::make_shared<HxRawBuf>();
                b->ensure(need);
                return b;
            }
            void release(std::shared_ptr<HxRawBuf> b, bool is_solid) {
                if (!b) return;
                std::lock_guard<std::mutex> lk(mtx);
                auto& vec = is_solid ? free_small : free_large;
                size_t cap_lim = is_solid ? 4u : 2u;
                if (vec.size() < cap_lim) vec.push_back(std::move(b));
            }
        };
        auto buf_pool = std::make_shared<PackBufPool>();

        uint32_t next_pack_id = 0u;
        HeteroEngine*            eng_p     = &eng;
        std::vector<AszPackDesc>* packs_p  = &packs;
        std::vector<DeferredCrc>* def_p    = &deferred_crcs;
        const uint32_t           enc_level = opts.level;

        // 非同期パック投入: 所有 HxRawBuf スライス版 (Read+FastCDC || Compress(RAM) || 16 MiB Aligned Async Disk Write!)
        auto submit_pack_owned_slice = [&](std::shared_ptr<HxRawBuf> buf, size_t buf_off, uint32_t raw_len,
                                           uint8_t sclass, bool is_solid, bool return_to_pool = true) -> bool {
            if (raw_len == 0u) {
                if (return_to_pool) buf_pool->release(std::move(buf), is_solid);
                return true;
            }
            if (pw_p->failed.load(std::memory_order_acquire)) { last_error = "Phase 2 HeteroEngine streaming compress failed"; return false; }
            pflow_p->acquire(raw_len);
            if (pw_p->failed.load(std::memory_order_acquire)) {
                pflow_p->release(raw_len);
                last_error = "Phase 2 HeteroEngine streaming compress failed";
                return false;
            }
            next_pack_id++;
            dispatch_group_enter(pack_grp);
            dispatch_async(pack_q, ^{
                if (!pw_p->failed.load(std::memory_order_relaxed)) {
                    uint64_t comp_bytes = 0u;
                    uint32_t pcrc = 0u;
                    uint8_t* direct_dst = writer_p->reserve_direct(HeteroEngine::worst_case_packed_size(raw_len));
                    bool cok = eng_p->compress_core(buf->data() + buf_off, raw_len, enc_level, nullptr, nullptr, nullptr,
                                                    &comp_bytes, &pcrc, nullptr,
                                                    direct_dst ? nullptr : &pw_p->pack_out_buf, direct_dst);
                    bool wok = cok && (direct_dst ? writer_p->commit_direct((size_t)comp_bytes)
                                                  : writer_p->append(pw_p->pack_out_buf.data(), (size_t)comp_bytes));
                    if (!wok) {
                        pw_p->failed.store(true, std::memory_order_release);
                    } else {
                        AszPackDesc pd = {};
                        pd.file_offset = pw_p->file_cursor;
                        pd.comp_size   = comp_bytes;
                        pd.raw_size    = raw_len;
                        pd.pack_crc32c = pcrc;
                        pd.solid_class = sclass;
                        pd.is_solid    = is_solid ? 1u : 0u;
                        packs_p->push_back(pd);
                        pw_p->file_cursor += comp_bytes;
                    }
                }
                if (return_to_pool) buf_pool->release(buf, is_solid);
                pflow_p->release(raw_len);
                dispatch_group_leave(pack_grp);
            });
            return true;
        };
        auto submit_pack_owned = [&](std::shared_ptr<HxRawBuf> buf, uint32_t raw_len,
                                     uint8_t sclass, bool is_solid, bool return_to_pool = true) -> bool {
            return submit_pack_owned_slice(std::move(buf), 0u, raw_len, sclass, is_solid, return_to_pool);
        };

        // 非同期パック投入: ゼロコピー mmap スパン版 (AszMappedFileGuard で寿命保証!)
        auto submit_pack_mapped = [&](std::shared_ptr<AszMappedFileGuard> mg, const uint8_t* raw_ptr,
                                      uint32_t raw_len, uint8_t sclass,
                                      uint32_t defer_cid = UINT32_MAX, uint32_t defer_eidx = UINT32_MAX) -> bool {
            if (raw_len == 0u) return true;
            if (pw_p->failed.load(std::memory_order_acquire)) { last_error = "Phase 2 HeteroEngine streaming compress failed"; return false; }
            pflow_p->acquire(raw_len);
            if (pw_p->failed.load(std::memory_order_acquire)) {
                pflow_p->release(raw_len);
                last_error = "Phase 2 HeteroEngine streaming compress failed";
                return false;
            }
            next_pack_id++;
            dispatch_group_enter(pack_grp);
            dispatch_async(pack_q, ^{
                (void)mg; // 非同期圧縮完了まで mmap + fd を保持!
                if (!pw_p->failed.load(std::memory_order_relaxed)) {
                    uint64_t comp_bytes = 0u;
                    uint32_t pcrc = 0u;
                    uint32_t slice_crc = 0u;
                    uint32_t* raw_crc_ptr = (defer_cid != UINT32_MAX) ? &slice_crc : nullptr;
                    uint8_t* direct_dst = writer_p->reserve_direct(HeteroEngine::worst_case_packed_size(raw_len));
                    bool cok = eng_p->compress_core(raw_ptr, raw_len, enc_level, nullptr, nullptr, nullptr,
                                                    &comp_bytes, &pcrc, raw_crc_ptr,
                                                    direct_dst ? nullptr : &pw_p->pack_out_buf, direct_dst);
                    bool wok = cok && (direct_dst ? writer_p->commit_direct((size_t)comp_bytes)
                                                  : writer_p->append(pw_p->pack_out_buf.data(), (size_t)comp_bytes));
                    if (!wok) {
                        pw_p->failed.store(true, std::memory_order_release);
                    } else {
                        AszPackDesc pd = {};
                        pd.file_offset = pw_p->file_cursor;
                        pd.comp_size   = comp_bytes;
                        pd.raw_size    = raw_len;
                        pd.pack_crc32c = pcrc;
                        pd.solid_class = sclass;
                        pd.is_solid    = 0u;
                        packs_p->push_back(pd);
                        pw_p->file_cursor += comp_bytes;
                        if (defer_cid != UINT32_MAX) {
                            def_p->push_back({ defer_cid, defer_eidx, raw_len, slice_crc });
                        }
                    }
                }
                pflow_p->release(raw_len);
                dispatch_group_leave(pack_grp);
            });
            return true;
        };

        // ── Phase A (48 ワーカー小ファイル先行読込 — 1-shot F_PREALLOCATE と完全並列重畳!) ─
        // Phase 0 (t~27ms) で起動した F_PREALLOCATE (~150ms) の裏で全小ファイル (< 64 KiB) を
        // 48 ワーカー openat IOPS 飽和で一括読込・指紋計算! 投入 (A_emit) は MEDIA B1 が
        // DISKQ を満杯にした直後に行うことで、書出開始を極限まで前倒し & アイドルギャップを根絶!
        std::vector<std::vector<uint32_t>> small_by_dir(scan_dirs.size());
        std::vector<uint32_t>              small_root;
        std::vector<uint32_t>              large_by_class[ASZ_NUM_CLASSES];

        for (size_t i = 0u; i < items.size(); ++i) {
            if (items[i].entry_type != ASZ_ENTRY_FILE || items[i].raw_size == 0u) continue;
            if (items[i].raw_size < ASZ_SMALL_FILE_THRESH) {
                if (items[i].dir_id != UINT32_MAX) small_by_dir[items[i].dir_id].push_back((uint32_t)i);
                else                               small_root.push_back((uint32_t)i);
            } else {
                uint8_t cls = opts.enable_solid ? items[i].solid_class : ASZ_CLASS_BINARY;
                large_by_class[cls].push_back((uint32_t)i);
            }
        }

        struct SmallDirGroup { uint32_t dir_id; std::vector<uint32_t> idxs; size_t bytes; };
        std::vector<SmallDirGroup> small_groups;
        small_groups.reserve(scan_dirs.size() + 1u);
        for (uint32_t d = 0u; d < (uint32_t)small_by_dir.size(); ++d) {
            if (small_by_dir[d].empty()) continue;
            size_t b = 0u;
            for (uint32_t idx : small_by_dir[d]) b += (size_t)items[idx].raw_size;
            small_groups.push_back({ d, std::move(small_by_dir[d]), b });
        }
        std::sort(small_groups.begin(), small_groups.end(), [&](const SmallDirGroup& a, const SmallDirGroup& b) {
            if (a.idxs.size() != b.idxs.size()) return a.idxs.size() > b.idxs.size();
            return scan_dirs[a.dir_id] < scan_dirs[b.dir_id];
        });
        if (!small_root.empty()) {
            size_t b = 0u;
            for (uint32_t idx : small_root) b += (size_t)items[idx].raw_size;
            small_groups.push_back({ UINT32_MAX, std::move(small_root), b });
        }

        static const size_t SMALL_WAVE_MAX = 32ull * 1024ull * 1024ull;
        HxRawBuf                 small_wave_buf;
        std::vector<uint32_t>    sw_item_idx;
        std::vector<size_t>      sw_buf_off;
        std::vector<AszChunkKey> sw_keys;
        size_t                   sg_pos = 0u;

        auto read_small_wave = [&]() -> bool {
            size_t sg_end = sg_pos;
            size_t wave_bytes = 0u;
            size_t wave_files = 0u;
            while (sg_end < small_groups.size()) {
                if (sg_end > sg_pos && wave_bytes + small_groups[sg_end].bytes > SMALL_WAVE_MAX) break;
                wave_bytes += small_groups[sg_end].bytes;
                wave_files += small_groups[sg_end].idxs.size();
                sg_end++;
            }

            small_wave_buf.ensure(wave_bytes);
            sw_item_idx.resize(wave_files);
            sw_buf_off.resize(wave_files);
            sw_keys.resize(wave_files);
            std::vector<size_t> grp_first(sg_end - sg_pos);
            std::vector<size_t> grp_count(sg_end - sg_pos);

            size_t fcur = 0u, bcur = 0u;
            for (size_t g = sg_pos; g < sg_end; ++g) {
                grp_first[g - sg_pos] = fcur;
                grp_count[g - sg_pos] = small_groups[g].idxs.size();
                for (uint32_t idx : small_groups[g].idxs) {
                    sw_item_idx[fcur] = idx;
                    sw_buf_off[fcur]  = bcur;
                    bcur += (size_t)items[idx].raw_size;
                    fcur++;
                }
            }

            ScanItem*              items_p   = items.data();
            const std::string*     sdirs_p   = scan_dirs.data();
            const SmallDirGroup*   sgrps_p   = small_groups.data() + sg_pos;
            const size_t*          gfirst_p  = grp_first.data();
            const size_t*          gcnt_p    = grp_count.data();
            const uint32_t*        widx_p    = sw_item_idx.data();
            const size_t*          woff_p    = sw_buf_off.data();
            uint8_t*               wbuf_p    = small_wave_buf.data();
            AszChunkKey*           wkeys_p   = sw_keys.data();
            const size_t           n_grps    = sg_end - sg_pos;
            const bool             do_dedup  = opts.enable_dedup;
            std::atomic<size_t>    next_g{0u};
            std::atomic<int>       read_err{-1};
            std::atomic<size_t>*   next_g_p  = &next_g;
            std::atomic<int>*      rerr_p    = &read_err;

            // 48 実スレッド (AszIoPool) で GCD 10 本上限を突破し APFS 小ファイル openat IOPS を最大飽和!
            const size_t n_workers = std::min((size_t)48u, n_grps);
            io_pool.run(n_workers, [&](size_t /*w*/) {
                while (true) {
                    if (rerr_p->load(std::memory_order_relaxed) >= 0) return;
                    size_t g = next_g_p->fetch_add(1u, std::memory_order_relaxed);
                    if (g >= n_grps) break;
                    uint32_t did = sgrps_p[g].dir_id;
                    int dfd = (did != UINT32_MAX) ? open(sdirs_p[did].c_str(), O_RDONLY | O_DIRECTORY) : -1;
                    size_t f0 = gfirst_p[g];
                    size_t fc = gcnt_p[g];
                    for (size_t k = 0u; k < fc; ++k) {
                        uint32_t idx = widx_p[f0 + k];
                        ScanItem& it = items_p[idx];
                        uint32_t flen = (uint32_t)it.raw_size;
                        uint8_t* dst  = wbuf_p + woff_p[f0 + k];
                        int fd = (dfd >= 0) ? openat(dfd, it.name.c_str(), O_RDONLY)
                                            : open(it.src_path.c_str(), O_RDONLY);
                        if (fd < 0) {
                            int exp = -1; rerr_p->compare_exchange_strong(exp, (int)idx);
                            if (dfd >= 0) close(dfd);
                            return;
                        }
                        bool rok = asz_read_all_fd(fd, dst, flen);
                        close(fd);
                        if (!rok) {
                            int exp = -1; rerr_p->compare_exchange_strong(exp, (int)idx);
                            if (dfd >= 0) close(dfd);
                            return;
                        }
                        if (it.solid_class == ASZ_CLASS_BINARY) {
                            it.solid_class = asz_classify_file(it.rel_path, dst, flen);
                        }
                        wkeys_p[f0 + k] = do_dedup
                                              ? asz_fingerprint_chunk(dst, flen)
                                              : AszChunkKey{ 0ULL, 0ULL, flen, hx_crc32c(dst, flen) };
                    }
                    if (dfd >= 0) close(dfd);
                }
            });

            int eidx = read_err.load();
            if (eidx >= 0) {
                const ScanItem& err_it = items[(size_t)eidx];
                std::string ep = !err_it.src_path.empty() ? err_it.src_path
                               : (err_it.dir_id != UINT32_MAX ? (scan_dirs[err_it.dir_id] + "/" + err_it.name) : err_it.rel_path);
                last_error = "Cannot read file: " + ep;
                return false;
            }
            sg_pos = sg_end;
            return true;
        };

        auto emit_loaded_small_wave = [&]() -> bool {
            const size_t wave_files = sw_item_idx.size();
            std::vector<uint32_t> wave_cls[ASZ_NUM_CLASSES];
            for (size_t k = 0u; k < wave_files; ++k) {
                uint32_t idx = sw_item_idx[k];
                entries[idx].solid_class = items[idx].solid_class;
                uint8_t cls = opts.enable_solid ? items[idx].solid_class : ASZ_CLASS_BINARY;
                wave_cls[cls].push_back((uint32_t)k);
            }
            for (uint8_t cls = 0u; cls < ASZ_NUM_CLASSES; ++cls) {
                auto& ks = wave_cls[cls];
                if (ks.empty()) continue;

                struct SortKey { uint64_t ext_key; uint32_t idx; uint32_t k; };
                std::vector<SortKey> skeys;
                skeys.reserve(ks.size());
                for (uint32_t k : ks) {
                    uint32_t idx = sw_item_idx[k];
                    skeys.push_back({ asz_ext_sort_key(items[idx].rel_path), idx, k });
                }
                std::sort(skeys.begin(), skeys.end(), [](const SortKey& a, const SortKey& b) {
                    if (a.ext_key != b.ext_key) return a.ext_key < b.ext_key;
                    return a.idx < b.idx;
                });

                auto spack = buf_pool->acquire(ASZ_SOLID_PACK_MAX + 64u, true);
                uint32_t spack_used = 0u;
                for (const SortKey& sk : skeys) {
                    uint32_t k    = sk.k;
                    uint32_t idx  = sk.idx;
                    uint32_t flen = (uint32_t)items[idx].raw_size;
                    const uint8_t* fptr = small_wave_buf.data() + sw_buf_off[k];
                    const AszChunkKey& key = sw_keys[k];

                    entries[idx].file_crc32c  = key.crc32c;
                    entries[idx].first_extent = (uint32_t)extents.size();
                    entries[idx].num_extents  = 1u;
                    stats.num_chunks_total++;

                    bool hit = false;
                    uint32_t existing_cid = 0u;
                    if (opts.enable_dedup && chunk_map.find(key, existing_cid)) {
                        extents.push_back({ existing_cid, 0u, flen, 0u });
                        stats.dedup_saved_bytes += flen;
                        hit = true;
                    }
                    if (!hit) {
                        if (spack_used > 0u && spack_used + flen + 4u > ASZ_SOLID_PACK_MAX) {
                            if (!submit_pack_owned(spack, spack_used, cls, true)) return false;
                            spack = buf_pool->acquire(ASZ_SOLID_PACK_MAX + 64u, true);
                            spack_used = 0u;
                        }
                        if (cls == ASZ_CLASS_CODE || cls == ASZ_CLASS_NUMERIC) {
                            while ((spack_used & 3u) != 0u) spack->data()[spack_used++] = 0u;
                        }
                        uint32_t cid = (uint32_t)chunks.size();
                        uint32_t off = spack_used;
                        memcpy(spack->data() + spack_used, fptr, flen);
                        spack_used += flen;

                        AszChunkDesc cd = { next_pack_id, off, flen, key.crc32c, key.hash_lo, key.hash_hi };
                        chunks.push_back(cd);
                        if (opts.enable_dedup) chunk_map.insert_new(key, cid);
                        extents.push_back({ cid, 0u, flen, 0u });
                        stats.unique_raw_bytes += flen;
                        stats.num_chunks_unique++;
                    }
                }
                if (spack_used > 0u) {
                    if (!submit_pack_owned(spack, spack_used, cls, true)) return false;
                } else {
                    buf_pool->release(std::move(spack), true);
                }
            }
            return true;
        };

        // 全小ファイルを 32 MiB 省メモリウェーブで 48 ワーカー読込＆即投入 (disk_q の F_PREALLOCATE + PACKQ と完全 3 重並列!)
        while (sg_pos < small_groups.size()) {
            if (!read_small_wave()) return abort_out();
            if (!emit_loaded_small_wave()) return abort_out();
        }
        small_wave_buf = HxRawBuf();
        {
            std::lock_guard<std::mutex> lk(buf_pool->mtx);
            buf_pool->free_small.clear();
        }
        sw_item_idx.clear(); sw_item_idx.shrink_to_fit();
        sw_buf_off.clear();  sw_buf_off.shrink_to_fit();
        sw_keys.clear();     sw_keys.shrink_to_fit();

        // ── Phase B: 省メモリ 16 MiB 1:1 インターリーブ型 2 パス並列読込/FastCDC + 非同期パック圧縮 ─
        // ・PACK_TARGET_MAX = 16 MiB (= HeteroEngine MB_BYTES = AszAlignedWriter 1 スロット) で
        //   ピーク RSS を ~300 MiB へ極小化 (重メモリ圧環境でも macOS スワップ発動ゼロ!)
        // ・MEDIA/BINARY はサイズ降順ソートにより重複ファイル対を 1:1 隣接化し DISKQ 枯渇ギャップを根絶!
        // ・末尾は MEDIA B2 で締め、CPU 圧縮テールをゼロ化!
        // 大容量かつ OS 利用可能ファイルキャッシュを超える場合のみ B2 を F_NOCACHE 直接 pread 化
        // (潤沢な RAM 環境では mmap + F_RDADVISE でウォーム 3〜14 GB/s、重メモリ圧環境ではキャッシュ保護!)
#if defined(__APPLE__) && defined(F_NOCACHE)
        bool use_direct_huge = false;
        if (total_raw >= 1536ull * 1024ull * 1024ull) {
            vm_statistics64_data_t vmst = {};
            mach_msg_type_number_t vmcnt = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vmst, &vmcnt) == KERN_SUCCESS) {
                const uint64_t avail_pages = (uint64_t)vmst.free_count
                                           + (uint64_t)vmst.external_page_count
                                           + (uint64_t)vmst.purgeable_count;
                const uint64_t avail_bytes = avail_pages * (uint64_t)vm_page_size;
                use_direct_huge = (total_raw + (total_raw >> 2u) > avail_bytes);
            } else {
                use_direct_huge = true;
            }
        }
#else
        const bool use_direct_huge = false;
#endif
        const uint64_t        MED_FILE_LIMIT  = 16ull * 1024ull * 1024ull;
        const size_t          MED_BATCH_BYTES = opts.enable_dedup
                                                    ? (32ull * 1024ull * 1024ull)
                                                    : (16ull * 1024ull * 1024ull);
        static const size_t   MED_BATCH_FILES = 384u;
        static const uint32_t PACK_TARGET_MAX = 16u * 1024u * 1024u;
        static_assert(PACK_TARGET_MAX == ASZ_LARGE_PACK_MAX,
                      "PACK_TARGET_MAX must match ASZ_LARGE_PACK_MAX");
        static const uint32_t MED_PACK_FLUSH  = PACK_TARGET_MAX;

        static const size_t B1_RING = 4u;
        struct B1DirectPool {
            std::mutex             mtx;
            std::vector<HxRawBuf*> free_bufs;
            ~B1DirectPool() { clear(); }
            void clear() {
                std::lock_guard<std::mutex> lk(mtx);
                for (HxRawBuf* p : free_bufs) delete p;
                free_bufs.clear();
            }
            std::shared_ptr<HxRawBuf> acquire(size_t need, std::shared_ptr<B1DirectPool> self) {
                HxRawBuf* raw = nullptr;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (!free_bufs.empty()) { raw = free_bufs.back(); free_bufs.pop_back(); }
                }
                if (!raw) raw = new HxRawBuf();
                raw->ensure(need);
                return std::shared_ptr<HxRawBuf>(raw, [self](HxRawBuf* p) {
                    if (!p) return;
                    bool keep = false;
                    {
                        std::lock_guard<std::mutex> lk(self->mtx);
                        if (self->free_bufs.size() < 2u) { self->free_bufs.push_back(p); keep = true; }
                    }
                    if (!keep) delete p;
                });
            }
        };
        auto b1_dpool = std::make_shared<B1DirectPool>();
        struct B2DirectPool {
            std::mutex             mtx;
            std::vector<HxRawBuf*> free_bufs;
            ~B2DirectPool() { clear(); }
            void clear() {
                std::lock_guard<std::mutex> lk(mtx);
                for (HxRawBuf* p : free_bufs) delete p;
                free_bufs.clear();
            }
            std::shared_ptr<HxRawBuf> acquire(size_t need, std::shared_ptr<B2DirectPool> self) {
                HxRawBuf* raw = nullptr;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    if (!free_bufs.empty()) { raw = free_bufs.back(); free_bufs.pop_back(); }
                }
                if (!raw) raw = new HxRawBuf();
                raw->ensure(need);
                return std::shared_ptr<HxRawBuf>(raw, [self](HxRawBuf* p) {
                    if (!p) return;
                    bool keep = false;
                    {
                        std::lock_guard<std::mutex> lk(self->mtx);
                        if (self->free_bufs.size() < 2u) { self->free_bufs.push_back(p); keep = true; }
                    }
                    if (!keep) delete p;
                });
            }
        };
        auto b2_dpool = std::make_shared<B2DirectPool>();

        std::vector<uint32_t> med_by_class[ASZ_NUM_CLASSES];
        std::vector<uint32_t> huge_by_class[ASZ_NUM_CLASSES];
        for (uint8_t cls = 0u; cls < ASZ_NUM_CLASSES; ++cls) {
            for (uint32_t idx : large_by_class[cls]) {
                if (items[idx].raw_size < MED_FILE_LIMIT) med_by_class[cls].push_back(idx);
                else                                      huge_by_class[cls].push_back(idx);
            }
            if (cls == ASZ_CLASS_MEDIA_COMP || cls == ASZ_CLASS_BINARY) {
                auto by_sz = [&](uint32_t a, uint32_t b) {
                    if (items[a].raw_size != items[b].raw_size) return items[a].raw_size > items[b].raw_size;
                    return a < b;
                };
                std::sort(med_by_class[cls].begin(),  med_by_class[cls].end(),  by_sz);
                std::sort(huge_by_class[cls].begin(), huge_by_class[cls].end(), by_sz);
            }
        }

        struct PhaseBStep { int pass; uint8_t cls; };
        static const PhaseBStep PB_STEPS[] = {
            // Pass 0 (ALL B1 < 16 MiB): 全 B1 を連続処理し、完了直後に B1 バッファを全解放して RSS 極小化!
            { 0, ASZ_CLASS_MEDIA_COMP }, // 1) 即座に DISKQ を飽和!
            { 0, ASZ_CLASS_TEXT       }, // 2) MEDIA B1 書出の裏で TEXT 圧縮
            { 0, ASZ_CLASS_BINARY     }, // 3) DISKQ 再充填
            { 0, ASZ_CLASS_CODE       }, // 4) BINARY 書出の裏で CODE 圧縮
            { 0, ASZ_CLASS_NUMERIC    },
            // Pass 1 (ALL B2 >= 16 MiB): F_NOCACHE 直接 pread (MEDIA 末尾締めでゼロ CPU テール!)
            { 1, ASZ_CLASS_BINARY     },
            { 1, ASZ_CLASS_TEXT       },
            { 1, ASZ_CLASS_CODE       },
            { 1, ASZ_CLASS_NUMERIC    },
            { 1, ASZ_CLASS_MEDIA_COMP },
        };

        bool b1_freed = false;
        for (const PhaseBStep& step : PB_STEPS) {
            const int     pass = step.pass;
            const uint8_t cls  = step.cls;
            if (pass == 1 && !b1_freed) {
                b1_dpool->clear();
                b1_freed = true;
            }
            auto& med_idxs  = med_by_class[cls];
            auto& huge_idxs = huge_by_class[cls];
            if ((pass == 0 && !med_idxs.empty()) || (pass == 1 && !huge_idxs.empty())) {

            std::shared_ptr<HxRawBuf> pbuf;
            uint32_t pbuf_used = 0u;
            const size_t PBUF_CAP = (size_t)PACK_TARGET_MAX + ASZ_CDC_MAX_SIZE + 16u;
            auto ensure_pbuf = [&]() {
                if (!pbuf) {
                    pbuf = buf_pool->acquire(PBUF_CAP, false);
                    pbuf_used = 0u;
                }
            };
            auto flush_pbuf = [&]() -> bool {
                if (pbuf_used == 0u) return true;
                bool ok = submit_pack_owned(std::move(pbuf), pbuf_used, cls, false, true);
                pbuf.reset();
                pbuf_used = 0u;
                return ok;
            };

            // ── (B1) 中ファイル群 (64 KiB .. MED_FILE_LIMIT): 2 スロット非同期ダブルバッファ + LPT 並列 read()/FastCDC ──
            if (pass == 0 && !med_idxs.empty()) {
                struct MedBatchPlan { size_t mi; size_t bc; };
                std::vector<MedBatchPlan> b1_plans;
                {
                    size_t mi = 0u;
                    while (mi < med_idxs.size()) {
                        size_t mj = mi;
                        size_t batch_bytes = 0u;
                        while (mj < med_idxs.size()) {
                            uint64_t fsz = items[med_idxs[mj]].raw_size;
                            size_t aligned_sz = (size_t)((fsz + 3ull) & ~3ull);
                            const size_t cur_lim = (opts.enable_dedup && (mj - mi) < 4u)
                                                       ? (48ull * 1024ull * 1024ull)
                                                       : MED_BATCH_BYTES;
                            if (mj > mi && (batch_bytes + aligned_sz > cur_lim || (mj - mi) >= MED_BATCH_FILES))
                                break;
                            batch_bytes += aligned_sz;
                            mj++;
                        }
                        b1_plans.push_back({ mi, mj - mi });
                        mi = mj;
                    }
                }

                struct MedBatchSlot {
                    std::shared_ptr<HxRawBuf>                 read_buf;
                    std::shared_ptr<HxRawBuf>                 owned_batch;
                    std::vector<size_t>                       foffs;
                    std::vector<uint32_t>                     work_order;
                    std::vector<std::vector<AszRawChunkSlice>> batch_chunks;
                    std::vector<uint32_t>                     batch_crcs;
                    size_t                                    mi    = 0u;
                    size_t                                    bc    = 0u;
                    size_t                                    cur_o = 0u;
                    int                                       err_idx = -1;
                };
                MedBatchSlot b1_slots[B1_RING];

                dispatch_queue_t b1_q            = asz_make_serial_q("aplz.arch.b1");
                dispatch_group_t b1_sgrp[B1_RING] = {
                    dispatch_group_create(), dispatch_group_create(),
                    dispatch_group_create(), dispatch_group_create()
                };
                dispatch_group_t b1_all_grp   = dispatch_group_create();
                struct B1WaitGuard {
                    dispatch_group_t g = nil;
                    ~B1WaitGuard() { if (g) dispatch_group_wait(g, DISPATCH_TIME_FOREVER); }
                } b1_guard{b1_all_grp};

                const ScanItem*     items_p   = items.data();
                const uint32_t*     med_p     = med_idxs.data();
                const MedBatchPlan* plans_p   = b1_plans.data();
                MedBatchSlot*       slots_p   = b1_slots;
                const bool          do_dd     = opts.enable_dedup;

                auto launch_b1 = [&](size_t b_idx) {
                    const size_t sid = b_idx & (B1_RING - 1u);
                    dispatch_group_t sgrp = b1_sgrp[sid];
                    dispatch_group_enter(sgrp);
                    dispatch_group_enter(b1_all_grp);
                    dispatch_async(b1_q, ^{
                        MedBatchSlot& sl = slots_p[sid];
                        const MedBatchPlan pl = plans_p[b_idx];
                        const size_t bc = pl.bc;
                        sl.mi      = pl.mi;
                        sl.bc      = bc;
                        sl.err_idx = -1;
                        sl.foffs.resize(bc);
                        sl.work_order.resize(bc);
                        size_t cur_o = 0u;
                        for (size_t k = 0u; k < bc; ++k) {
                            sl.foffs[k] = cur_o;
                            sl.work_order[k] = (uint32_t)k;
                            cur_o += (size_t)((items_p[med_p[pl.mi + k]].raw_size + 3ull) & ~3ull);
                        }
                        sl.cur_o = cur_o;

                        // LPT スケジューリング: サイズ降順にワーカーへ配分しバッチ末尾のストラグラー待ちを根絶!
                        if (bc > 1u) {
                            const uint32_t* idxs_base = med_p + pl.mi;
                            std::sort(sl.work_order.begin(), sl.work_order.end(), [&](uint32_t a, uint32_t b) {
                                return items_p[idxs_base[a]].raw_size > items_p[idxs_base[b]].raw_size;
                            });
                        }

                        uint8_t* bbuf_p = nullptr;
                        if (do_dd) {
                            sl.read_buf = b1_dpool->acquire(cur_o, b1_dpool);
                            bbuf_p = sl.read_buf->data();
                            if (sl.batch_chunks.size() < bc) sl.batch_chunks.resize(bc);
                            for (size_t k = 0u; k < bc; ++k) sl.batch_chunks[k].clear();
                        } else {
                            sl.owned_batch = buf_pool->acquire(cur_o, false);
                            bbuf_p = sl.owned_batch->data();
                            sl.batch_crcs.assign(bc, 0u);
                        }

                        const uint32_t* idxs_p  = med_p + pl.mi;
                        const size_t*   foffs_p = sl.foffs.data();
                        const uint32_t* ord_p   = sl.work_order.data();
                        auto*           bch_p   = do_dd ? sl.batch_chunks.data() : nullptr;
                        uint32_t*       bcrc_p  = do_dd ? nullptr : sl.batch_crcs.data();
                        std::atomic<size_t> next_wi{0u};
                        std::atomic<int>    rerr{-1};
                        std::atomic<size_t>* next_wi_p = &next_wi;
                        std::atomic<int>*    rerr_p    = &rerr;

                        // L2 キャッシュ融合 1 パス (ファイル毎に read 直後の熱い L2 キャッシュ上で FastCDC+FP!)
                        const size_t nw = std::min((size_t)12u, bc);
                        io_pool_p->run(nw, [&](size_t /*w*/) {
                            while (true) {
                                if (rerr_p->load(std::memory_order_relaxed) >= 0) return;
                                size_t wi = next_wi_p->fetch_add(1u, std::memory_order_relaxed);
                                if (wi >= bc) break;
                                uint32_t k   = ord_p[wi];
                                uint32_t idx = idxs_p[k];
                                const ScanItem& it = items_p[idx];
                                uint32_t flen = (uint32_t)it.raw_size;
                                uint8_t* dst  = bbuf_p + foffs_p[k];
                                int fd = open(it.src_path.c_str(), O_RDONLY);
                                if (fd < 0) {
                                    int exp = -1; rerr_p->compare_exchange_strong(exp, (int)idx);
                                    return;
                                }
                                bool rok = asz_read_all_fd(fd, dst, flen);
                                close(fd);
                                if (!rok) {
                                    int exp = -1; rerr_p->compare_exchange_strong(exp, (int)idx);
                                    return;
                                }
                                uint32_t pad = (uint32_t)(((flen + 3u) & ~3u) - flen);
                                for (uint32_t p = 0u; p < pad; ++p) dst[flen + p] = 0u;

                                if (do_dd) {
                                    auto& local = bch_p[k];
                                    local.reserve(flen / 48000u + 2u);
                                    size_t pos = 0u;
                                    while (pos < flen) {
                                        uint32_t cut = asz_fastcdc_next_cut(dst + pos, flen - pos);
                                        AszChunkKey key = asz_fingerprint_chunk(dst + pos, cut);
                                        local.push_back({ pos, cut, key });
                                        pos += cut;
                                    }
                                } else {
                                    bcrc_p[k] = hx_crc32c(dst, flen);
                                }
                            }
                        });
                        sl.err_idx = rerr.load();
                        dispatch_group_leave(sgrp);
                        dispatch_group_leave(b1_all_grp);
                    });
                };

                const size_t n_batches = b1_plans.size();
                const size_t b1_ahead  = std::min(n_batches, (size_t)1u);
                for (size_t pb = 0u; pb < b1_ahead; ++pb) launch_b1(pb);
                for (size_t b = 0u; b < n_batches; ++b) {
                    const size_t sid = b & (B1_RING - 1u);
                    dispatch_group_wait(b1_sgrp[sid], DISPATCH_TIME_FOREVER);
                    MedBatchSlot& sl = b1_slots[sid];
                    if (sl.err_idx >= 0) {
                        dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER);
                        if (sl.owned_batch) buf_pool->release(std::move(sl.owned_batch), false);
                        last_error = "Cannot read file: " + items[(size_t)sl.err_idx].src_path;
                        return abort_out();
                    }
                    // 次バッチの読込+FastCDC を即先行起動し、現バッチの dedup+copy と完全オーバーラップ!
                    if (b + b1_ahead < n_batches) launch_b1(b + b1_ahead);

                    if (!opts.enable_dedup) {
                        if (!flush_pbuf()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                        uint32_t pid = next_pack_id;
                        for (size_t k = 0u; k < sl.bc; ++k) {
                            uint32_t idx  = med_idxs[sl.mi + k];
                            uint32_t flen = (uint32_t)items[idx].raw_size;
                            uint32_t cid  = (uint32_t)chunks.size();
                            chunks.push_back({ pid, (uint32_t)sl.foffs[k], flen, sl.batch_crcs[k], 0ULL, 0ULL });
                            entries[idx].first_extent = (uint32_t)extents.size();
                            entries[idx].num_extents  = 1u;
                            entries[idx].file_crc32c  = sl.batch_crcs[k];
                            extents.push_back({ cid, 0u, flen, 0u });
                            stats.num_chunks_total++;
                            stats.num_chunks_unique++;
                            stats.unique_raw_bytes += flen;
                        }
                        if (!submit_pack_owned(std::move(sl.owned_batch), (uint32_t)sl.cur_o, cls, false, true)) {
                            dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER);
                            return abort_out();
                        }
                    } else {
                        // ゼロコピー連続スパン直投入 (B1 読込バッファ上の連続一意チャンク群を memcpy ゼロで直接パック投入!)
                        std::shared_ptr<HxRawBuf> cur_rbuf = sl.read_buf;
                        const uint8_t* bbuf_p = cur_rbuf->data();
                        const uint8_t* span_ptr = nullptr;
                        uint32_t       span_len = 0u;
                        const bool     need_align4 = (cls == ASZ_CLASS_CODE || cls == ASZ_CLASS_NUMERIC);
                        const uint32_t min_zc = (cls == ASZ_CLASS_MEDIA_COMP)
                                                    ? (4u * 1024u * 1024u) : (8u * 1024u * 1024u);

                        auto flush_b1_span = [&]() -> bool {
                            if (span_len == 0u) return true;
                            size_t boff = (size_t)(span_ptr - bbuf_p);
                            bool ok = submit_pack_owned_slice(cur_rbuf, boff, span_len, cls, false, false);
                            span_ptr = nullptr; span_len = 0u;
                            return ok;
                        };
                        auto mat_b1_span = [&]() {
                            if (span_len == 0u) return;
                            ensure_pbuf();
                            memcpy(pbuf->data() + pbuf_used, span_ptr, span_len);
                            pbuf_used += span_len;
                            span_ptr = nullptr; span_len = 0u;
                        };

                        for (size_t k = 0u; k < sl.bc; ++k) {
                            uint32_t idx = med_idxs[sl.mi + k];
                            const uint8_t* fptr = bbuf_p + sl.foffs[k];
                            entries[idx].first_extent = (uint32_t)extents.size();
                            uint32_t file_crc = 0u;
                            for (const AszRawChunkSlice& rc : sl.batch_chunks[k]) {
                                file_crc = hx_crc32c_combine(file_crc, rc.key.crc32c, rc.length);
                                stats.num_chunks_total++;
                                uint32_t existing_cid = 0u;
                                if (chunk_map.find(rc.key, existing_cid)) {
                                    extents.push_back({ existing_cid, 0u, rc.length, 0u });
                                    stats.dedup_saved_bytes += rc.length;
                                    if (span_len >= min_zc) {
                                        if (!flush_b1_span()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                    } else if (span_len > 0u) {
                                        mat_b1_span();
                                    }
                                    continue;
                                }
                                const uint8_t* cptr = fptr + rc.offset;
                                if (pbuf_used == 0u) {
                                    if (span_len == 0u) {
                                        if (!need_align4 || ((rc.offset & 3u) == 0u)) {
                                            span_ptr = cptr;
                                            uint32_t cid = (uint32_t)chunks.size();
                                            chunks.push_back({ next_pack_id, 0u, rc.length,
                                                               rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                            chunk_map.insert_new(rc.key, cid);
                                            extents.push_back({ cid, 0u, rc.length, 0u });
                                            span_len = rc.length;
                                            stats.unique_raw_bytes += rc.length;
                                            stats.num_chunks_unique++;
                                            if (span_len >= MED_PACK_FLUSH) {
                                                if (!flush_b1_span()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                            }
                                            continue;
                                        }
                                    } else {
                                        size_t gap = (cptr >= span_ptr + span_len) ? (size_t)(cptr - (span_ptr + span_len)) : SIZE_MAX;
                                        if (gap <= 3u && span_len + gap + rc.length <= MED_PACK_FLUSH) {
                                            uint32_t off = (uint32_t)(cptr - span_ptr);
                                            uint32_t cid = (uint32_t)chunks.size();
                                            chunks.push_back({ next_pack_id, off, rc.length,
                                                               rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                            chunk_map.insert_new(rc.key, cid);
                                            extents.push_back({ cid, 0u, rc.length, 0u });
                                            span_len = off + rc.length;
                                            stats.unique_raw_bytes += rc.length;
                                            stats.num_chunks_unique++;
                                            if (span_len >= MED_PACK_FLUSH) {
                                                if (!flush_b1_span()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                            }
                                            continue;
                                        }
                                        if (!flush_b1_span()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                        if (!need_align4 || ((rc.offset & 3u) == 0u)) {
                                            span_ptr = cptr;
                                            uint32_t cid = (uint32_t)chunks.size();
                                            chunks.push_back({ next_pack_id, 0u, rc.length,
                                                               rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                            chunk_map.insert_new(rc.key, cid);
                                            extents.push_back({ cid, 0u, rc.length, 0u });
                                            span_len = rc.length;
                                            stats.unique_raw_bytes += rc.length;
                                            stats.num_chunks_unique++;
                                            continue;
                                        }
                                    }
                                }
                                if (pbuf_used > 0u && pbuf_used + rc.length + 4u > MED_PACK_FLUSH) {
                                    if (!flush_pbuf()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                    if (!need_align4 || ((rc.offset & 3u) == 0u)) {
                                        span_ptr = cptr;
                                        uint32_t cid = (uint32_t)chunks.size();
                                        chunks.push_back({ next_pack_id, 0u, rc.length,
                                                           rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                        chunk_map.insert_new(rc.key, cid);
                                        extents.push_back({ cid, 0u, rc.length, 0u });
                                        span_len = rc.length;
                                        stats.unique_raw_bytes += rc.length;
                                        stats.num_chunks_unique++;
                                        continue;
                                    }
                                }
                                ensure_pbuf();
                                if (need_align4) {
                                    uint32_t want_align = (uint32_t)(rc.offset & 3u);
                                    while ((pbuf_used & 3u) != want_align) pbuf->data()[pbuf_used++] = 0u;
                                }
                                uint32_t cid = (uint32_t)chunks.size();
                                uint32_t off = pbuf_used;
                                memcpy(pbuf->data() + pbuf_used, cptr, rc.length);
                                pbuf_used += rc.length;
                                chunks.push_back({ next_pack_id, off, rc.length,
                                                   rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                chunk_map.insert_new(rc.key, cid);
                                extents.push_back({ cid, 0u, rc.length, 0u });
                                stats.unique_raw_bytes += rc.length;
                                stats.num_chunks_unique++;
                            }
                            entries[idx].file_crc32c = file_crc;
                            entries[idx].num_extents = (uint32_t)extents.size() - entries[idx].first_extent;
                        }
                        if (span_len >= min_zc || (pbuf_used == 0u && b + 1u == n_batches && span_len > 0u)) {
                            if (!flush_b1_span()) { dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                        } else if (span_len > 0u) {
                            mat_b1_span();
                        }
                        cur_rbuf.reset();
                        sl.read_buf.reset();
                    }
                }
                dispatch_group_wait(b1_all_grp, DISPATCH_TIME_FOREVER);
            }

            // ── (B2) 巨大ファイル群 (>= MED_FILE_LIMIT): 統合 2 スロット非同期ダブルバッファ F_NOCACHE/mmap + FastCDC ──
            if (pass == 1 && !huge_idxs.empty()) {
                if (!opts.enable_dedup) {
                    if (!flush_pbuf()) return abort_out();
                    for (uint32_t idx : huge_idxs) {
                        const ScanItem& it = items[idx];
                        const size_t fsize = (size_t)it.raw_size;
                        int fd = open(it.src_path.c_str(), O_RDONLY);
                        if (fd < 0) { last_error = "Cannot open file: " + it.src_path; return abort_out(); }
                        void* m = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
                        if (m == MAP_FAILED) { close(fd); last_error = "mmap failed: " + it.src_path; return abort_out(); }
                        auto mg = std::make_shared<AszMappedFileGuard>(m, fsize, fd);
                        const uint8_t* fdata = (const uint8_t*)m;

                        entries[idx].first_extent = (uint32_t)extents.size();
                        entries[idx].file_crc32c  = 0u;
                        size_t foff = 0u;
                        while (foff < fsize) {
                            uint32_t slen = (uint32_t)std::min((size_t)PACK_TARGET_MAX, fsize - foff);
                            if (slen >= 1024u * 1024u) hx_advise_read_fd(fd, (uint64_t)foff, (uint64_t)slen);
                            uint32_t pid = next_pack_id;
                            uint32_t cid = (uint32_t)chunks.size();
                            chunks.push_back({ pid, 0u, slen, 0u, 0ULL, 0ULL });
                            extents.push_back({ cid, 0u, slen, 0u });
                            if (!submit_pack_mapped(mg, fdata + foff, slen, cls, cid, idx)) return abort_out();
                            stats.num_chunks_total++;
                            stats.num_chunks_unique++;
                            stats.unique_raw_bytes += slen;
                            foff += slen;
                        }
                        entries[idx].num_extents = (uint32_t)extents.size() - entries[idx].first_extent;
                    }
                } else {
                    // 重複排除 ON: 統合 2 スロット非同期ダブルバッファ
                    // ・大容量アーカイブ (>= 1.5 GiB): F_NOCACHE 直接 pread で OS ページキャッシュ追い出し &
                    //   vm_fault/munmap TLB shootdown を根絶しつつ 3.2+ GB/s でゼロコピー投入!
                    // ・中小アーカイブ (< 1.5 GiB): mmap + F_RDADVISE でウォームキャッシュ 14+ GB/s を維持!
                    const size_t WIN_BYTES = use_direct_huge ? (32ull * 1024ull * 1024ull)
                                                             : (64ull * 1024ull * 1024ull);
                    const size_t SLICE_B   = 8ull * 1024ull * 1024ull;

                    struct B2SpanPlan {
                        uint32_t item_idx;
                        size_t   win_off;
                        size_t   win_len;
                        bool     is_first_win;
                        bool     is_last_win;
                    };
                    struct B2WinPlan {
                        std::vector<B2SpanPlan> spans;
                    };
                    std::vector<B2WinPlan> win_plans;
                    {
                        B2WinPlan cur;
                        size_t cur_bytes = 0u;
                        for (uint32_t idx : huge_idxs) {
                            const size_t fsz = (size_t)items[idx].raw_size;
                            if (fsz > WIN_BYTES) {
                                if (!cur.spans.empty()) {
                                    win_plans.push_back(std::move(cur));
                                    cur.spans.clear();
                                    cur_bytes = 0u;
                                }
                                for (size_t woff = 0u; woff < fsz; woff += WIN_BYTES) {
                                    size_t wlen = std::min(WIN_BYTES, fsz - woff);
                                    B2WinPlan wp;
                                    wp.spans.push_back({ idx, woff, wlen, woff == 0u, woff + wlen == fsz });
                                    win_plans.push_back(std::move(wp));
                                }
                            } else {
                                if (!cur.spans.empty() && cur_bytes + fsz > WIN_BYTES) {
                                    win_plans.push_back(std::move(cur));
                                    cur.spans.clear();
                                    cur_bytes = 0u;
                                }
                                cur.spans.push_back({ idx, 0u, fsz, true, true });
                                cur_bytes += fsz;
                            }
                        }
                        if (!cur.spans.empty()) win_plans.push_back(std::move(cur));
                    }

                    // b2_dpool は PB_STEPS 外で共有 (クラス間の 32 MiB 再確保・ゼロフォルトを排除)

                    struct HugeSliceJob {
                        int            fd;
                        const uint8_t* fdata;      // mmap 時: ファイル先頭
                        uint8_t*       direct_dst; // direct 時: win_buf 内スライス書込先 (16 KiB アライン)
                        size_t         base;       // ファイル絶対オフセット
                        size_t         end;
                    };
                    struct B2WinSlot {
                        std::shared_ptr<HxRawBuf>                        win_buf; // direct 時のみ使用
                        std::vector<std::shared_ptr<AszMappedFileGuard>> mgs;
                        std::vector<const uint8_t*>                      span_bases; // スパン先頭ポインタ (rc.offset - sp.win_off)
                        std::vector<size_t>                              span_buf_offs;
                        std::vector<size_t>                              span_slice_first;
                        std::vector<size_t>                              span_slice_cnt;
                        std::vector<std::vector<AszRawChunkSlice>>       slice_out;
                        bool                                             failed = false;
                        std::string                                      err_msg;
                    };
                    static const size_t B2_RING = 4u;
                    B2WinSlot b2_slots[B2_RING];
                    std::shared_ptr<AszMappedFileGuard> carry_mg; // b2_q シリアル専用 (複数ウィンドウ跨ぎファイル共有)

                    dispatch_queue_t b2_q       = asz_make_serial_q("aplz.arch.b2.io");
                    dispatch_queue_t b2_cdc_q   = asz_make_serial_q("aplz.arch.b2.cdc");
                    dispatch_group_t b2_sgrp[B2_RING] = {
                        dispatch_group_create(), dispatch_group_create(),
                        dispatch_group_create(), dispatch_group_create()
                    };
                    dispatch_group_t b2_all_grp = dispatch_group_create();
                    struct B2WaitGuard {
                        dispatch_group_t g = nil;
                        ~B2WaitGuard() { if (g) dispatch_group_wait(g, DISPATCH_TIME_FOREVER); }
                    } b2_guard{b2_all_grp};

                    const ScanItem*  items_p  = items.data();
                    const B2WinPlan* wplans_p = win_plans.data();
                    B2WinSlot*       bslots_p = b2_slots;
                    auto*            carry_p  = &carry_mg;

                    auto launch_b2 = [&](size_t w_idx) {
                        const size_t sid = w_idx & (B2_RING - 1u);
                        dispatch_group_t sgrp = b2_sgrp[sid];
                        dispatch_group_enter(sgrp);
                        dispatch_group_enter(b2_all_grp);
                        dispatch_async(b2_q, ^{
                            B2WinSlot& sl = bslots_p[sid];
                            const B2WinPlan& wp = wplans_p[w_idx];
                            const size_t nsp = wp.spans.size();
                            sl.failed = false;
                            sl.err_msg.clear();
                            sl.win_buf.reset();
                            sl.mgs.resize(nsp);
                            sl.span_bases.resize(nsp);
                            sl.span_buf_offs.resize(nsp);
                            sl.span_slice_first.resize(nsp);
                            sl.span_slice_cnt.resize(nsp);

                            size_t total_direct_bytes = 0u;
                            if (use_direct_huge) {
                                for (size_t k = 0u; k < nsp; ++k) {
                                    sl.span_buf_offs[k] = total_direct_bytes;
                                    total_direct_bytes += (wp.spans[k].win_len + 16383u) & ~(size_t)16383u;
                                }
                                sl.win_buf = b2_dpool->acquire(total_direct_bytes, b2_dpool);
                                if (!sl.win_buf || !sl.win_buf->data()) {
                                    sl.failed = true; sl.err_msg = "Out of memory allocating B2 direct buffer";
                                }
                            }

                            std::vector<HugeSliceJob> sjobs;
                            for (size_t k = 0u; !sl.failed && k < nsp; ++k) {
                                const B2SpanPlan& sp = wp.spans[k];
                                const ScanItem& it = items_p[sp.item_idx];
                                std::shared_ptr<AszMappedFileGuard> mg;
                                if (sp.is_first_win) {
                                    const size_t fsz = (size_t)it.raw_size;
                                    int fd = open(it.src_path.c_str(), O_RDONLY);
                                    if (fd < 0) {
                                        sl.failed = true; sl.err_msg = "Cannot open file: " + it.src_path;
                                        break;
                                    }
                                    if (use_direct_huge) {
#if defined(__APPLE__) && defined(F_NOCACHE)
                                        (void)fcntl(fd, F_NOCACHE, 1);
#endif
                                        mg = std::make_shared<AszMappedFileGuard>(MAP_FAILED, 0u, fd);
                                    } else {
                                        void* m = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
                                        if (m == MAP_FAILED) {
                                            close(fd);
                                            sl.failed = true; sl.err_msg = "mmap failed: " + it.src_path;
                                            break;
                                        }
                                        mg = std::make_shared<AszMappedFileGuard>(m, fsz, fd);
                                    }
                                    if (!sp.is_last_win) *carry_p = mg;
                                } else {
                                    mg = *carry_p;
                                    if (sp.is_last_win) carry_p->reset();
                                }
                                sl.mgs[k] = mg;
                                // mmap パスでは 8 MiB スライス毎の重複発行を避け、ウィンドウ/スパン単位 (最大 64 MiB) で 1 回だけ先行 F_RDADVISE!
                                if (!use_direct_huge && sp.win_len >= 1024u * 1024u) {
                                    hx_advise_read_fd(mg->fd, (uint64_t)sp.win_off, (uint64_t)sp.win_len);
                                }
                                uint8_t* direct_span_base = use_direct_huge ? (sl.win_buf->data() + sl.span_buf_offs[k]) : nullptr;
                                sl.span_bases[k] = use_direct_huge ? (const uint8_t*)direct_span_base
                                                                   : ((const uint8_t*)mg->ptr + sp.win_off);

                                sl.span_slice_first[k] = sjobs.size();
                                size_t n_sl = (sp.win_len + SLICE_B - 1u) / SLICE_B;
                                sl.span_slice_cnt[k] = n_sl;
                                for (size_t si = 0u; si < n_sl; ++si) {
                                    size_t b = sp.win_off + si * SLICE_B;
                                    size_t e = std::min(sp.win_off + sp.win_len, b + SLICE_B);
                                    uint8_t* ddst = use_direct_huge ? (direct_span_base + (b - sp.win_off)) : nullptr;
                                    sjobs.push_back({ mg->fd, use_direct_huge ? nullptr : (const uint8_t*)mg->ptr, ddst, b, e });
                                }
                            }

                            if (!sl.failed && !sjobs.empty()) {
                                const size_t nsj = sjobs.size();
                                if (sl.slice_out.size() < nsj) sl.slice_out.resize(nsj);
                                for (size_t i = 0u; i < nsj; ++i) sl.slice_out[i].clear();

                                // LPT 順 (8 MiB フルスライス先行 → 端数スライス末尾)
                                std::vector<uint32_t> sorder(nsj);
                                for (size_t i = 0u; i < nsj; ++i) sorder[i] = (uint32_t)i;
                                std::sort(sorder.begin(), sorder.end(), [&](uint32_t a, uint32_t b) {
                                    return (sjobs[a].end - sjobs[a].base) > (sjobs[b].end - sjobs[b].base);
                                });

                                const HugeSliceJob* sj_p  = sjobs.data();
                                const uint32_t*     ord_p = sorder.data();
                                auto*               so_p  = sl.slice_out.data();
                                std::atomic<bool>   read_fail{false};
                                std::atomic<size_t> next_sj{0u};
                                std::atomic<bool>*  rf_p  = &read_fail;
                                std::atomic<size_t>* nsj_p = &next_sj;
                                const size_t b2_nw = std::min((size_t)8u, nsj);
                                if (use_direct_huge) {
                                    // 半二重 NVMe 調停 (2 MiB×16 ワークスティーリング pread を専用実スレッドで実施 →
                                    // 完了即座に b2_cdc_q へ 8 MiB FastCDC+FP を非同期委譲して I/O と CPU を完全分離!)
                                    struct IoSubJob { int fd; uint8_t* dst; size_t off; size_t len; };
                                    std::vector<IoSubJob> ijobs;
                                    ijobs.reserve(nsj * 4u);
                                    static const size_t IO_CHUNK = 2ull * 1024ull * 1024ull;
                                    for (size_t wi = 0u; wi < nsj; ++wi) {
                                        const HugeSliceJob& sj = sj_p[ord_p[wi]];
                                        size_t slen = sj.end - sj.base;
                                        for (size_t o = 0u; o < slen; o += IO_CHUNK) {
                                            ijobs.push_back({ sj.fd, sj.direct_dst + o, sj.base + o, std::min(IO_CHUNK, slen - o) });
                                        }
                                    }
                                    const IoSubJob* ij_p = ijobs.data();
                                    const size_t    nij  = ijobs.size();
                                    std::atomic<size_t> next_ij{0u};
                                    const size_t io_nw = std::min((size_t)8u, nij);
                                    {
                                        std::lock_guard<std::mutex> rlk(*nvme_mtx_p);
                                        io_pool_p->run(io_nw, [&](size_t /*w*/) {
                                            while (true) {
                                                if (rf_p->load(std::memory_order_relaxed)) return;
                                                size_t i = next_ij.fetch_add(1u, std::memory_order_relaxed);
                                                if (i >= nij) break;
                                                if (!asz_pread_all_fd(ij_p[i].fd, ij_p[i].dst, ij_p[i].len, (off_t)ij_p[i].off)) {
                                                    rf_p->store(true, std::memory_order_release);
                                                    return;
                                                }
                                            }
                                        });
                                    }
                                    sl.mgs.clear();
                                    if (read_fail.load(std::memory_order_acquire)) {
                                        sl.failed  = true;
                                        sl.err_msg = "Direct pread failed on huge file";
                                        dispatch_group_leave(sgrp);
                                        dispatch_group_leave(b2_all_grp);
                                        return;
                                    }
                                    auto jobs_sp = std::make_shared<std::vector<HugeSliceJob>>(std::move(sjobs));
                                    auto ord_sp  = std::make_shared<std::vector<uint32_t>>(std::move(sorder));
                                    dispatch_async(b2_cdc_q, ^{
                                        const HugeSliceJob* csj_p  = jobs_sp->data();
                                        const uint32_t*     cord_p = ord_sp->data();
                                        const size_t        cnsj   = jobs_sp->size();
                                        auto*               cso_p  = bslots_p[sid].slice_out.data();
                                        std::atomic<size_t> cnext{0u};
                                        std::atomic<size_t>* cn_p  = &cnext;
                                        const size_t cnw = std::min((size_t)10u, cnsj);
                                        dispatch_apply(cnw, par_q, ^(size_t /*w*/) {
                                            while (true) {
                                                size_t wi = cn_p->fetch_add(1u, std::memory_order_relaxed);
                                                if (wi >= cnsj) break;
                                                uint32_t sj_i = cord_p[wi];
                                                const HugeSliceJob& sj = csj_p[sj_i];
                                                const size_t slen = sj.end - sj.base;
                                                const uint8_t* slice_ptr = sj.direct_dst;
                                                auto& local = cso_p[sj_i];
                                                local.reserve(slen / 48000u + 4u);
                                                size_t loff = 0u;
                                                while (loff < slen) {
                                                    uint32_t cut = asz_fastcdc_next_cut(slice_ptr + loff, slen - loff);
                                                    AszChunkKey key = asz_fingerprint_chunk(slice_ptr + loff, cut);
                                                    local.push_back({ sj.base + loff, cut, key });
                                                    loff += cut;
                                                }
                                            }
                                        });
                                        dispatch_group_leave(sgrp);
                                        dispatch_group_leave(b2_all_grp);
                                    });
                                    return;
                                } else {
                                    dispatch_apply(b2_nw, par_q, ^(size_t /*w*/) {
                                        while (true) {
                                            if (rf_p->load(std::memory_order_relaxed)) return;
                                            size_t wi = nsj_p->fetch_add(1u, std::memory_order_relaxed);
                                            if (wi >= nsj) break;
                                            uint32_t sj_i = ord_p[wi];
                                            const HugeSliceJob& sj = sj_p[sj_i];
                                            const size_t slen = sj.end - sj.base;
                                            const uint8_t* slice_ptr = sj.fdata + sj.base;
                                            auto& local = so_p[sj_i];
                                            local.reserve(slen / 48000u + 4u);
                                            size_t loff = 0u;
                                            while (loff < slen) {
                                                uint32_t cut = asz_fastcdc_next_cut(slice_ptr + loff, slen - loff);
                                                AszChunkKey key = asz_fingerprint_chunk(slice_ptr + loff, cut);
                                                local.push_back({ sj.base + loff, cut, key });
                                                loff += cut;
                                            }
                                        }
                                    });
                                }
                                if (read_fail.load(std::memory_order_acquire)) {
                                    sl.failed  = true;
                                    sl.err_msg = "Direct pread failed on huge file";
                                }
                            }
                            // direct 時は読込完了直後に fd 参照を解放 (win_buf のみ保持!)
                            if (use_direct_huge) sl.mgs.clear();
                            dispatch_group_leave(sgrp);
                            dispatch_group_leave(b2_all_grp);
                        });
                    };

                    const size_t n_wins = win_plans.size();
                    std::shared_ptr<AszMappedFileGuard> cur_mg;
                    std::shared_ptr<HxRawBuf>           cur_wbuf;
                    uint32_t       cur_crc   = 0u;
                    const uint8_t* span_ptr  = nullptr;
                    uint32_t       span_len  = 0u;

                    auto flush_span = [&]() -> bool {
                        if (span_len == 0u) return true;
                        bool ok = false;
                        if (use_direct_huge) {
                            size_t boff = (size_t)(span_ptr - cur_wbuf->data());
                            ok = submit_pack_owned_slice(cur_wbuf, boff, span_len, cls, false, false);
                        } else {
                            ok = submit_pack_mapped(cur_mg, span_ptr, span_len, cls);
                        }
                        span_ptr = nullptr; span_len = 0u;
                        return ok;
                    };
                    auto mat_span = [&]() {
                        if (span_len == 0u) return;
                        ensure_pbuf();
                        memcpy(pbuf->data() + pbuf_used, span_ptr, span_len);
                        pbuf_used += span_len;
                        span_ptr = nullptr; span_len = 0u;
                    };

                    const size_t b2_ahead = std::min(n_wins, (size_t)3u);
                    for (size_t pw_i = 0u; pw_i < b2_ahead; ++pw_i) launch_b2(pw_i);
                    for (size_t w = 0u; w < n_wins; ++w) {
                        const size_t sid = w & (B2_RING - 1u);
                        dispatch_group_wait(b2_sgrp[sid], DISPATCH_TIME_FOREVER);
                        B2WinSlot& sl = b2_slots[sid];
                        if (sl.failed) {
                            dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER);
                            last_error = sl.err_msg;
                            return abort_out();
                        }
                        // 先読み 2 ウィンドウを維持しつつ読込+FastCDC と dedup を完全オーバーラップ!
                        if (w + b2_ahead < n_wins) launch_b2(w + b2_ahead);

                        if (use_direct_huge) cur_wbuf = sl.win_buf;

                        const B2WinPlan& wp = win_plans[w];
                        for (size_t fk = 0u; fk < wp.spans.size(); ++fk) {
                            const B2SpanPlan& sp = wp.spans[fk];
                            uint32_t idx = sp.item_idx;
                            const uint8_t* span_base = sl.span_bases[fk];
                            if (sp.is_first_win) {
                                if (!use_direct_huge) cur_mg = sl.mgs[fk];
                                cur_crc   = 0u;
                                span_ptr  = nullptr;
                                span_len  = 0u;
                                entries[idx].first_extent = (uint32_t)extents.size();
                            }

                            size_t s0 = sl.span_slice_first[fk];
                            size_t sc = sl.span_slice_cnt[fk];
                            for (size_t si = 0u; si < sc; ++si) {
                                for (const AszRawChunkSlice& rc : sl.slice_out[s0 + si]) {
                                    cur_crc = hx_crc32c_combine(cur_crc, rc.key.crc32c, rc.length);
                                    stats.num_chunks_total++;

                                    uint32_t existing_cid = 0u;
                                    if (chunk_map.find(rc.key, existing_cid)) {
                                        extents.push_back({ existing_cid, 0u, rc.length, 0u });
                                        stats.dedup_saved_bytes += rc.length;
                                        if (span_len >= 8u * 1024u * 1024u) {
                                            if (!flush_span()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                        } else if (span_len > 0u) {
                                            mat_span();
                                        }
                                        continue;
                                    }

                                    const uint8_t* cptr = span_base + (rc.offset - sp.win_off);
                                    if (pbuf_used == 0u &&
                                        (span_len == 0u || (span_ptr + span_len == cptr && span_len + rc.length <= PACK_TARGET_MAX))) {
                                        if (span_len == 0u) span_ptr = cptr;
                                        uint32_t cid = (uint32_t)chunks.size();
                                        chunks.push_back({ next_pack_id, span_len, rc.length,
                                                           rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                        chunk_map.insert_new(rc.key, cid);
                                        extents.push_back({ cid, 0u, rc.length, 0u });
                                        span_len += rc.length;
                                        stats.unique_raw_bytes += rc.length;
                                        stats.num_chunks_unique++;
                                        if (span_len >= PACK_TARGET_MAX) {
                                            if (!flush_span()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                        }
                                        continue;
                                    }
                                    if (span_len > 0u) {
                                        if (!flush_span()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                        if (pbuf_used == 0u && rc.length <= PACK_TARGET_MAX) {
                                            span_ptr = cptr;
                                            uint32_t cid = (uint32_t)chunks.size();
                                            chunks.push_back({ next_pack_id, 0u, rc.length,
                                                               rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                            chunk_map.insert_new(rc.key, cid);
                                            extents.push_back({ cid, 0u, rc.length, 0u });
                                            span_len = rc.length;
                                            stats.unique_raw_bytes += rc.length;
                                            stats.num_chunks_unique++;
                                            continue;
                                        }
                                    }
                                    if (pbuf_used > 0u && pbuf_used + rc.length + 4u > PACK_TARGET_MAX) {
                                        if (!flush_pbuf()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                    }
                                    ensure_pbuf();
                                    if (cls == ASZ_CLASS_CODE || cls == ASZ_CLASS_NUMERIC) {
                                        uint32_t want_align = (uint32_t)(rc.offset & 3u);
                                        while ((pbuf_used & 3u) != want_align) pbuf->data()[pbuf_used++] = 0u;
                                    }
                                    uint32_t cid = (uint32_t)chunks.size();
                                    uint32_t off = pbuf_used;
                                    memcpy(pbuf->data() + pbuf_used, cptr, rc.length);
                                    pbuf_used += rc.length;
                                    chunks.push_back({ next_pack_id, off, rc.length,
                                                       rc.key.crc32c, rc.key.hash_lo, rc.key.hash_hi });
                                    chunk_map.insert_new(rc.key, cid);
                                    extents.push_back({ cid, 0u, rc.length, 0u });
                                    stats.unique_raw_bytes += rc.length;
                                    stats.num_chunks_unique++;
                                }
                            }
                            if (sp.is_last_win) {
                                entries[idx].file_crc32c = cur_crc;
                                const uint32_t min_zero_copy = (cls == ASZ_CLASS_MEDIA_COMP)
                                    ? (4u * 1024u * 1024u) : (8u * 1024u * 1024u);
                                if (span_len >= min_zero_copy || huge_idxs.size() == 1u ||
                                    (pbuf_used == 0u && w + 1u == n_wins && fk + 1u == wp.spans.size() && span_len > 0u)) {
                                    if (!flush_span()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                } else if (span_len > 0u) {
                                    mat_span();
                                }
                                entries[idx].num_extents = (uint32_t)extents.size() - entries[idx].first_extent;
                                cur_mg.reset();
                            } else if (use_direct_huge && span_len > 0u) {
                                // direct モードはウィンドウ毎に win_buf が切り替わるため境界でフラッシュ/退避
                                const uint32_t min_zero_copy = (cls == ASZ_CLASS_MEDIA_COMP)
                                    ? (4u * 1024u * 1024u) : (8u * 1024u * 1024u);
                                if (span_len >= min_zero_copy) {
                                    if (!flush_span()) { dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER); return abort_out(); }
                                } else {
                                    mat_span();
                                }
                            }
                            if (!use_direct_huge) sl.mgs[fk].reset();
                        }
                        if (use_direct_huge) {
                            cur_wbuf.reset();
                            sl.win_buf.reset();
                        }
                    }
                    dispatch_group_wait(b2_all_grp, DISPATCH_TIME_FOREVER);
                }
            }

            if (!flush_pbuf()) return abort_out();
            }
        }
        b1_dpool->clear();
        b2_dpool->clear();

        // 全非同期パックの圧縮・書出投入完了を待機し、遅延 CRC (--no-dedup 巨大ファイル) を反映
        dispatch_group_wait(pack_grp, DISPATCH_TIME_FOREVER);
        pw.pack_out_buf = HxRawBuf(); // パック用出力バッファを即時解放
        if (pw.failed.load(std::memory_order_acquire)) {
            last_error = "Phase 2 HeteroEngine streaming compress failed";
            return abort_out();
        }
        uint64_t file_cursor = pw.file_cursor;
        for (const auto& dc : deferred_crcs) {
            chunks[dc.chunk_id].crc32c = dc.crc;
            entries[dc.entry_idx].file_crc32c = hx_crc32c_combine(entries[dc.entry_idx].file_crc32c, dc.crc, dc.slice_len);
        }

        // ── Phase C: セントラルディレクトリを Phase 2 圧縮して末尾へ書き出し ──────
        AszDirHeader dhdr = {};
        dhdr.num_packs        = (uint32_t)packs.size();
        dhdr.num_chunks       = (uint32_t)chunks.size();
        dhdr.num_entries      = (uint32_t)entries.size();
        dhdr.num_extents      = (uint32_t)extents.size();
        dhdr.string_pool_size = (uint64_t)str_pool.size();
        dhdr.total_raw_bytes  = total_raw;

        size_t dir_raw_size = sizeof(dhdr)
                            + packs.size()   * sizeof(AszPackDesc)
                            + chunks.size()  * sizeof(AszChunkDesc)
                            + entries.size() * sizeof(AszEntryDesc)
                            + extents.size() * sizeof(AszExtentDesc)
                            + str_pool.size();
        std::vector<uint8_t> dir_raw(dir_raw_size);
        uint8_t* dp = dir_raw.data();
        auto put_vec = [&](const void* src, size_t bytes) {
            if (bytes > 0u) { memcpy(dp, src, bytes); dp += bytes; }
        };
        put_vec(&dhdr, sizeof(dhdr));
        put_vec(packs.data(),   packs.size()   * sizeof(AszPackDesc));
        put_vec(chunks.data(),  chunks.size()  * sizeof(AszChunkDesc));
        put_vec(entries.data(), entries.size() * sizeof(AszEntryDesc));
        put_vec(extents.data(), extents.size() * sizeof(AszExtentDesc));
        put_vec(str_pool.data(), str_pool.size());

        std::vector<uint8_t> dir_comp;
        if (!eng.compress(dir_raw.data(), dir_raw.size(), 3u, dir_comp)) {
            last_error = "Failed to compress Central Directory";
            return abort_out();
        }
        uint64_t dir_off = file_cursor;
        if (!writer.append(dir_comp.data(), dir_comp.size())) {
            last_error = "Failed to write Central Directory";
            return abort_out();
        }
        file_cursor += (uint64_t)dir_comp.size();

        // 先頭 AszFileHeader を書き戻して最終フラッシュ & クローズ
        memcpy(fhdr.magic, ASZ_MAGIC, 4);
        fhdr.version             = ASZ_VERSION;
        fhdr.flags               = (opts.enable_dedup ? ASZ_FLAG_DEDUP : 0u)
                                 | (opts.enable_solid ? ASZ_FLAG_SOLID : 0u);
        fhdr.level               = opts.level;
        fhdr.directory_offset    = dir_off;
        fhdr.directory_comp_size = (uint64_t)dir_comp.size();
        fhdr.directory_raw_size  = (uint32_t)dir_raw.size();
        fhdr.header_crc32c       = hx_crc32c((const uint8_t*)&fhdr, offsetof(AszFileHeader, header_crc32c));

        if (!writer.finalize(fhdr)) {
            unlink(tmp_path.c_str());
            last_error = "Failed to finalize archive output";
            return false;
        }
        committed_out = true;
        if (rename(tmp_path.c_str(), out_asz_path.c_str()) != 0) {
            unlink(tmp_path.c_str());
            last_error = "rename failed";
            return false;
        }

        stats.num_packs           = (uint32_t)packs.size();
        stats.final_archive_bytes = file_cursor;
        stats.elapsed_s           = CACurrentMediaTime() - t0;
        if (out_stats) *out_stats = stats;
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 2. O(1) セントラルディレクトリ読み込み & 厳密構造検証
    // ═══════════════════════════════════════════════════════════════════════════
    bool parse_directory_from_mem(const uint8_t* data, size_t size, AszParsedDir& out) {
        if (size < sizeof(AszFileHeader)) { last_error = "Archive too small"; return false; }
        memcpy(&out.fhdr, data, sizeof(AszFileHeader));
        if (memcmp(out.fhdr.magic, ASZ_MAGIC, 4) != 0) {
            last_error = "Invalid .aplz magic";
            return false;
        }
        if (out.fhdr.version != ASZ_VERSION) {
            last_error = "Unsupported .aplz version " + std::to_string(out.fhdr.version) + " (requires APLZ v4)";
            return false;
        }
        uint32_t exp_hcrc = hx_crc32c((const uint8_t*)&out.fhdr, offsetof(AszFileHeader, header_crc32c));
        if (out.fhdr.header_crc32c != exp_hcrc) {
            last_error = "AszFileHeader CRC32C mismatch (corrupted header)";
            return false;
        }
        if (out.fhdr.directory_offset > size ||
            out.fhdr.directory_comp_size > size - out.fhdr.directory_offset) {
            last_error = "Central Directory out of file bounds";
            return false;
        }

        std::vector<uint8_t> dir_raw;
        if (!eng.decompress(data + out.fhdr.directory_offset, (size_t)out.fhdr.directory_comp_size, dir_raw) ||
            dir_raw.size() != out.fhdr.directory_raw_size ||
            dir_raw.size() < sizeof(AszDirHeader)) {
            last_error = "Failed to decompress or verify Central Directory";
            return false;
        }

        const uint8_t* p   = dir_raw.data();
        const uint8_t* end = p + dir_raw.size();
        memcpy(&out.dhdr, p, sizeof(AszDirHeader));
        p += sizeof(AszDirHeader);

        size_t need = (size_t)out.dhdr.num_packs   * sizeof(AszPackDesc)
                    + (size_t)out.dhdr.num_chunks  * sizeof(AszChunkDesc)
                    + (size_t)out.dhdr.num_entries * sizeof(AszEntryDesc)
                    + (size_t)out.dhdr.num_extents * sizeof(AszExtentDesc)
                    + (size_t)out.dhdr.string_pool_size;
        if ((size_t)(end - p) != need) {
            last_error = "Central Directory layout size mismatch";
            return false;
        }

        out.packs.resize(out.dhdr.num_packs);
        if (!out.packs.empty()) { memcpy(out.packs.data(), p, out.packs.size() * sizeof(AszPackDesc)); p += out.packs.size() * sizeof(AszPackDesc); }
        out.chunks.resize(out.dhdr.num_chunks);
        if (!out.chunks.empty()) { memcpy(out.chunks.data(), p, out.chunks.size() * sizeof(AszChunkDesc)); p += out.chunks.size() * sizeof(AszChunkDesc); }
        out.entries.resize(out.dhdr.num_entries);
        if (!out.entries.empty()) { memcpy(out.entries.data(), p, out.entries.size() * sizeof(AszEntryDesc)); p += out.entries.size() * sizeof(AszEntryDesc); }
        out.extents.resize(out.dhdr.num_extents);
        if (!out.extents.empty()) { memcpy(out.extents.data(), p, out.extents.size() * sizeof(AszExtentDesc)); p += out.extents.size() * sizeof(AszExtentDesc); }
        out.str_pool.assign((const char*)p, (size_t)out.dhdr.string_pool_size);

        // 全テーブル境界 & セキュリティ事前検証
        for (const auto& pk : out.packs) {
            if (pk.file_offset > size || pk.comp_size > size - pk.file_offset) {
                last_error = "Pack offset out of bounds";
                return false;
            }
        }
        for (const auto& ch : out.chunks) {
            if (ch.pack_id >= out.packs.size() ||
                (uint64_t)ch.offset_in_pack + ch.raw_size > out.packs[ch.pack_id].raw_size) {
                last_error = "Chunk bounds invalid";
                return false;
            }
        }
        for (const auto& ex : out.extents) {
            if (ex.chunk_id >= out.chunks.size() ||
                (uint64_t)ex.offset_in_chunk + ex.length > out.chunks[ex.chunk_id].raw_size) {
                last_error = "Extent bounds invalid";
                return false;
            }
        }
        for (const auto& en : out.entries) {
            if ((uint64_t)en.path_off + en.path_len > out.str_pool.size() ||
                (uint64_t)en.target_off + en.target_len > out.str_pool.size() ||
                (uint64_t)en.first_extent + en.num_extents > out.extents.size()) {
                last_error = "Entry metadata out of bounds";
                return false;
            }
            if (!asz_is_safe_rel_path(out.entry_path(en))) {
                last_error = "Unsafe path rejected (Zip-Slip protection): " + out.entry_path(en);
                return false;
            }
        }
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 3. O(1) 一覧取得 (`asz l`)
    // ═══════════════════════════════════════════════════════════════════════════
    bool list(const std::string& asz_path, std::vector<AszListEntry>& out_entries, AszArchiveSummary& out_sum) {
        last_error.clear();
        int fd = open(asz_path.c_str(), O_RDONLY);
        if (fd < 0) { last_error = "Cannot open archive: " + asz_path; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); last_error = "fstat failed"; return false; }
        size_t sz = (size_t)st.st_size;
        void* m = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); last_error = "mmap failed"; return false; }

        AszParsedDir dir;
        bool ok = parse_directory_from_mem((const uint8_t*)m, sz, dir);
        munmap(m, sz);
        close(fd);
        if (!ok) return false;

        out_entries.clear();
        out_entries.reserve(dir.entries.size());
        for (const auto& e : dir.entries) {
            out_entries.push_back({
                dir.entry_path(e), dir.entry_target(e),
                e.raw_size, e.mtime_ns, e.file_crc32c, e.num_extents,
                e.mode, e.entry_type, e.solid_class
            });
        }
        uint64_t uniq_bytes = 0u;
        for (const auto& ch : dir.chunks) uniq_bytes += ch.raw_size;

        out_sum.version            = dir.fhdr.version;
        out_sum.flags              = dir.fhdr.flags;
        out_sum.level              = dir.fhdr.level;
        out_sum.archive_bytes      = sz;
        out_sum.total_raw_bytes    = dir.dhdr.total_raw_bytes;
        out_sum.unique_chunk_bytes = uniq_bytes;
        out_sum.num_packs          = dir.dhdr.num_packs;
        out_sum.num_chunks         = dir.dhdr.num_chunks;
        out_sum.num_entries        = dir.dhdr.num_entries;
        out_sum.num_extents        = dir.dhdr.num_extents;
        out_sum.dir_comp_bytes     = (uint32_t)dir.fhdr.directory_comp_size;
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 4. 展開 (`asz x`: 全展開 & O(1) 256 KiB ブロック単位ランダムアクセス部分展開)
    // ═══════════════════════════════════════════════════════════════════════════
    bool extract(
        const std::string&              asz_path,
        const std::string&              out_dir,
        const std::vector<std::string>& filters,
        AszExtractStats*                out_stats = nullptr
    ) {
        last_error.clear();
        CFTimeInterval t0 = CACurrentMediaTime();

        int fd = open(asz_path.c_str(), O_RDONLY);
        if (fd < 0) { last_error = "Cannot open archive: " + asz_path; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); last_error = "fstat failed"; return false; }
        size_t sz = (size_t)st.st_size;
        void* m = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); last_error = "mmap failed"; return false; }
        const uint8_t* mapped = (const uint8_t*)m;

        AszParsedDir dir;
        if (!parse_directory_from_mem(mapped, sz, dir)) {
            munmap(m, sz); close(fd); return false;
        }

        // フィルタ対象エントリ選別
        std::vector<uint32_t> selected;
        selected.reserve(dir.entries.size());
        uint64_t sel_raw_bytes = 0u;
        for (uint32_t i = 0u; i < dir.entries.size(); ++i) {
            std::string ep = dir.entry_path(dir.entries[i]);
            bool match = filters.empty();
            for (const std::string& raw_f : filters) {
                std::string f = asz_strip_trailing_slashes(raw_f);
                if (ep == f || (ep.size() > f.size() && ep.compare(0, f.size(), f) == 0 && ep[f.size()] == '/')) {
                    match = true; break;
                }
            }
            if (match) {
                selected.push_back(i);
                if (dir.entries[i].entry_type == ASZ_ENTRY_FILE) sel_raw_bytes += dir.entries[i].raw_size;
            }
        }
        if (!filters.empty() && selected.empty()) {
            munmap(m, sz); close(fd);
            last_error = "No entries matched filter";
            return false;
        }

        if (!asz_mkdir_p(out_dir)) {
            munmap(m, sz); close(fd);
            last_error = "Cannot create output directory: " + out_dir;
            return false;
        }

        // フィルタ指定かつ選択バイト数が総パック容量の 25% 未満ならブロック単位部分復号を使用!
        uint64_t total_pack_raw = 0u;
        for (const auto& pk : dir.packs) total_pack_raw += pk.raw_size;
        bool use_partial = (!filters.empty() && total_pack_raw > 0u && sel_raw_bytes * 4u < total_pack_raw);

        AszExtractStats stats;
        stats.used_partial = use_partial;

        // 現在の umask を 1 回だけ取得 (99% の通常権限 0644/0755 で fchmod syscall を完全省略!)
        mode_t cur_umask = umask(0);
        umask(cur_umask);

        dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        if (!use_partial) maybe_warmup_gpu_decode(eng, dir);

        // フル展開用バイト予算制 Pack LRU キャッシュ (最大 16 スロット / 160 MiB 上限・未初期化 HxRawBuf)
        AszPackLruCache cache;

        auto get_decoded_pack = [&](uint32_t pid) -> const AszPackLruCache::Slot* {
            if (const auto* hit = cache.find(pid)) return hit;
            const AszPackDesc& pk = dir.packs[pid];
            int victim = cache.prepare_slot(pk.raw_size);
            if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
            const uint8_t* pbytes = mapped + pk.file_offset;
            if (!asz_verify_pack_stream_crc(pbytes, (size_t)pk.comp_size, pk.pack_crc32c)) {
                last_error = "Pack CRC32C mismatch (corrupted archive)";
                return nullptr;
            }
            cache.slots[victim].buf.ensure(pk.raw_size);
            size_t dec_sz = 0u;
            if (!cache.slots[victim].buf.data() ||
                !eng.decompress_into(pbytes, (size_t)pk.comp_size,
                                     cache.slots[victim].buf.data(), pk.raw_size, &dec_sz) ||
                dec_sz != pk.raw_size) {
                last_error = "Pack decompression failed";
                return nullptr;
            }
            cache.commit_slot(victim, pid, dec_sz);
            stats.packs_decoded++;
            stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
            return &cache.slots[victim];
        };

        // 各 Pack への選択済み Extent 参照数を集計 (非共有大パックのゼロバッファ直展開判定に使用)
        std::vector<uint32_t> pack_ext_refs(dir.packs.size(), 0u);
        if (!use_partial) {
            for (uint32_t idx : selected) {
                const AszEntryDesc& en = dir.entries[idx];
                if (en.entry_type != ASZ_ENTRY_FILE) continue;
                for (uint32_t ei = 0u; ei < en.num_extents; ++ei) {
                    uint32_t pid = dir.chunks[dir.extents[en.first_extent + ei].chunk_id].pack_id;
                    pack_ext_refs[pid]++;
                }
            }
        }

        // Phase 1: ディレクトリ & 必要親ディレクトリを安全に一括先行作成 (並列ファイル書出前の安全性保証!)
        std::unordered_set<std::string> created_dirs;
        created_dirs.reserve(256u);
        std::vector<std::pair<std::string, uint16_t>> dir_chmods;
        std::vector<uint32_t> file_entries;
        std::vector<uint32_t> link_entries;
        file_entries.reserve(selected.size());

        bool ok = true;
        auto ensure_rel_dir_cached = [&](const std::string& rel_d) -> bool {
            if (rel_d.empty()) return true;
            if (created_dirs.find(rel_d) != created_dirs.end()) return true;
            if (!asz_mkdir_rel_safe(out_dir, rel_d)) return false;
            created_dirs.insert(rel_d);
            return true;
        };

        for (uint32_t idx : selected) {
            const AszEntryDesc& en = dir.entries[idx];
            std::string rel = dir.entry_path(en);
            if (en.entry_type == ASZ_ENTRY_DIR) {
                if (!ensure_rel_dir_cached(rel)) {
                    last_error = "mkdir failed: " + out_dir + "/" + rel;
                    ok = false; break;
                }
                dir_chmods.push_back({ out_dir + "/" + rel, (uint16_t)(en.mode & 0777u) });
                stats.extracted_dirs++;
            } else {
                std::string preldir = asz_parent_dir(rel);
                if (!ensure_rel_dir_cached(preldir)) {
                    last_error = "mkdir parent failed (possible symlink traversal): " + out_dir + "/" + rel;
                    ok = false; break;
                }
                if (en.entry_type == ASZ_ENTRY_FILE) file_entries.push_back(idx);
                else                                 link_entries.push_back(idx);
            }
        }

        // ファイルは Pack 順・オフセット順に整列 (各 Pack 復号を厳密 1 回に抑えつつ同 Pack 群を並列展開!)
        if (ok && !use_partial) {
            std::stable_sort(file_entries.begin(), file_entries.end(), [&](uint32_t a, uint32_t b) {
                const AszEntryDesc& ea = dir.entries[a];
                const AszEntryDesc& eb = dir.entries[b];
                uint32_t pa = (ea.num_extents > 0u) ? dir.chunks[dir.extents[ea.first_extent].chunk_id].pack_id : UINT32_MAX;
                uint32_t pb = (eb.num_extents > 0u) ? dir.chunks[dir.extents[eb.first_extent].chunk_id].pack_id : UINT32_MAX;
                if (pa != pb) return pa < pb;
                uint32_t offa = (ea.num_extents > 0u) ? dir.chunks[dir.extents[ea.first_extent].chunk_id].offset_in_pack : 0u;
                uint32_t offb = (eb.num_extents > 0u) ? dir.chunks[dir.extents[eb.first_extent].chunk_id].offset_in_pack : 0u;
                return offa < offb;
            });
        }

        // Phase 2: 通常ファイル展開
        HxRawBuf range_tmp;
        if (ok && use_partial) {
            // O(1) ブロック単位ランダムアクセス部分展開パス (同一 Pack 連続 Extent をラン結合し重複ブロック復号を根絶!)
            for (uint32_t idx : file_entries) {
                const AszEntryDesc& en = dir.entries[idx];
                std::string rel  = dir.entry_path(en);
                std::string full = out_dir + "/" + rel;

                int ofd = asz_open_create_safe(full.c_str(), 0600);
                if (ofd < 0) { last_error = "Cannot create file: " + full; ok = false; break; }
                if (en.raw_size >= 256u * 1024u) hx_preallocate_fd(ofd, en.raw_size);

                uint32_t crc_st = asz_crc32c_init();
                uint64_t written = 0u;
                uint32_t ei = 0u;
                while (ei < en.num_extents && ok) {
                    const AszExtentDesc& ex0 = dir.extents[en.first_extent + ei];
                    const AszChunkDesc&  ch0 = dir.chunks[ex0.chunk_id];
                    const uint32_t       pid = ch0.pack_id;
                    const AszPackDesc&   pk  = dir.packs[pid];
                    const uint64_t run_start = (uint64_t)ch0.offset_in_pack + ex0.offset_in_chunk;
                    uint64_t       run_len   = 0u;
                    uint32_t       ej        = ei;
                    while (ej < en.num_extents) {
                        const AszExtentDesc& ex = dir.extents[en.first_extent + ej];
                        const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                        if (ch.pack_id != pid ||
                            (uint64_t)ch.offset_in_pack + ex.offset_in_chunk != run_start + run_len) {
                            break;
                        }
                        if (run_len > 0u && run_len + ex.length > ASZ_LARGE_PACK_MAX) break;
                        run_len += ex.length;
                        ej++;
                    }
                    if (run_len > 0u) {
                        range_tmp.ensure((size_t)run_len);
                        if (!range_tmp.data()) { last_error = "Out of memory in partial extract"; ok = false; break; }
                        uint32_t bdec = 0u;
                        if (!eng.decompress_range(mapped + pk.file_offset, (size_t)pk.comp_size,
                                                  run_start, run_len, range_tmp.data(), &bdec)) {
                            last_error = "Partial range decompression failed";
                            ok = false; break;
                        }
                        stats.blocks_decoded += bdec;
                        uint64_t off_in_run = 0u;
                        for (uint32_t ek = ei; ek < ej; ++ek) {
                            const AszExtentDesc& ex = dir.extents[en.first_extent + ek];
                            const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                            const uint8_t* ptr = range_tmp.data() + off_in_run;
                            if (ex.offset_in_chunk == 0u && ex.length == ch.raw_size &&
                                hx_crc32c(ptr, ex.length) != ch.crc32c) {
                                last_error = "Chunk CRC32C mismatch";
                                ok = false; break;
                            }
                            off_in_run += ex.length;
                        }
                        if (!ok) break;
                        crc_st = asz_crc32c_update(crc_st, range_tmp.data(), (size_t)run_len);
                        if (!hx_write_all_fd(ofd, range_tmp.data(), (size_t)run_len)) {
                            last_error = "File write failed: " + full; ok = false; break;
                        }
                        written += run_len;
                    }
                    ei = ej;
                }
                if (ok && (written != en.raw_size || asz_crc32c_final(crc_st) != en.file_crc32c)) {
                    last_error = "File integrity mismatch (CRC32C/size): " + rel;
                    ok = false;
                }
                if (ok) {
                    fchmod(ofd, en.mode & 0777u);
                    asz_set_mtime_ns_fd(ofd, en.mtime_ns);
                }
                if (close(ofd) != 0) ok = false;
                if (!ok) { unlink(full.c_str()); break; }
                stats.extracted_bytes += written;
                stats.extracted_files++;
            }
        } else if (ok) {
            // フル展開パス: 同 Pack 複数ファイルは親ディレクトリ別グルーピング並列書出、大単体ファイルはゼロバッファ直ストリーム展開!
            auto file_single_pack_id = [&](uint32_t idx) -> uint32_t {
                const AszEntryDesc& en = dir.entries[idx];
                if (en.num_extents == 0u) return UINT32_MAX - 1u; // 空ファイル群
                uint32_t pid0 = dir.chunks[dir.extents[en.first_extent].chunk_id].pack_id;
                for (uint32_t ei = 1u; ei < en.num_extents; ++ei) {
                    if (dir.chunks[dir.extents[en.first_extent + ei].chunk_id].pack_id != pid0)
                        return UINT32_MAX; // マルチパック跨ぎ
                }
                return pid0;
            };

            size_t fi = 0u;
            while (fi < file_entries.size() && ok) {
                uint32_t idx0 = file_entries[fi];
                uint32_t pid0 = file_single_pack_id(idx0);

                // (A) 同一 Pack (または空ファイル群) に属する連続ファイル群を収集
                size_t fj = fi + 1u;
                if (pid0 != UINT32_MAX) {
                    while (fj < file_entries.size() && file_single_pack_id(file_entries[fj]) == pid0) {
                        fj++;
                    }
                }
                size_t group_cnt = fj - fi;

                // Path 2B: 複数ファイル (Solid Pack 等) → Pack を 1 回復号し、親ディレクトリ単位グルーピング + 4 ワーカー並列書出!
                // ・APFS の O_CREAT カタログロックは 3〜4 スレッドが最速 (8+ スレッドはロック競合で劣化)
                // ・親ディレクトリ単位にまとめることで同一ディレクトリ vnode ロック競合を根絶しつつ VFS namecache を最大活用!
                if (group_cnt >= 2u && pid0 != UINT32_MAX) {
                    const AszPackLruCache::Slot* pdata = nullptr;
                    if (pid0 != UINT32_MAX - 1u) {
                        pdata = get_decoded_pack(pid0);
                        if (!pdata) { ok = false; break; }
                    }
                    const uint8_t* pack_bytes = pdata ? pdata->data() : nullptr;
                    const AszParsedDir* dir_p = &dir;
                    const std::string*  od_p  = &out_dir;

                    struct DirBatch {
                        std::vector<uint32_t> entries;
                    };
                    std::unordered_map<std::string, size_t> dir_map;
                    dir_map.reserve(std::min(group_cnt, (size_t)512u));
                    std::vector<DirBatch> dir_batches;
                    for (size_t k = fi; k < fj; ++k) {
                        uint32_t eidx = file_entries[k];
                        std::string rel = dir.entry_path(dir.entries[eidx]);
                        std::string pdir = asz_parent_dir(rel);
                        auto it = dir_map.find(pdir);
                        if (it == dir_map.end()) {
                            size_t di = dir_batches.size();
                            dir_map.emplace(std::move(pdir), di);
                            dir_batches.push_back({ { eidx } });
                        } else {
                            dir_batches[it->second].entries.push_back(eidx);
                        }
                    }

                    std::atomic<int>      first_err{-1};
                    std::atomic<uint64_t> batch_bytes{0u};
                    std::atomic<int>*      first_err_p   = &first_err;
                    std::atomic<uint64_t>* batch_bytes_p = &batch_bytes;

                    auto extract_one_entry = [&](uint32_t eidx) -> bool {
                        const AszEntryDesc& en = dir_p->entries[eidx];
                        std::string rel  = dir_p->entry_path(en);
                        std::string full = *od_p + "/" + rel;
                        mode_t want_mode = (mode_t)(en.mode & 0777u);

                        int ofd = asz_open_create_safe(full.c_str(), want_mode);
                        if (ofd < 0) return false;
                        if (en.raw_size >= 256u * 1024u) hx_preallocate_fd(ofd, en.raw_size);

                        uint32_t crc_st = asz_crc32c_init();
                        uint64_t written = 0u;
                        bool lok = true;
                        for (uint32_t ei = 0u; ei < en.num_extents; ++ei) {
                            const AszExtentDesc& ex = dir_p->extents[en.first_extent + ei];
                            const AszChunkDesc&  ch = dir_p->chunks[ex.chunk_id];
                            const uint8_t* ptr = pack_bytes + ch.offset_in_pack + ex.offset_in_chunk;
                            crc_st = asz_crc32c_update(crc_st, ptr, ex.length);
                            if (ex.length > 0u && !hx_write_all_fd(ofd, ptr, ex.length)) {
                                lok = false; break;
                            }
                            written += ex.length;
                        }
                        if (lok && (written != en.raw_size || asz_crc32c_final(crc_st) != en.file_crc32c)) {
                            lok = false;
                        }
                        if (lok) {
                            if ((want_mode & cur_umask) != 0u) fchmod(ofd, want_mode);
                            asz_set_mtime_ns_fd(ofd, en.mtime_ns);
                        }
                        if (close(ofd) != 0) lok = false;
                        if (!lok) {
                            unlink(full.c_str());
                            return false;
                        }
                        batch_bytes_p->fetch_add(written, std::memory_order_relaxed);
                        return true;
                    };
                    const auto* ext_fn_p = &extract_one_entry;

                    if (dir_batches.size() >= 4u) {
                        std::sort(dir_batches.begin(), dir_batches.end(),
                                  [](const DirBatch& a, const DirBatch& b) { return a.entries.size() > b.entries.size(); });
                        // 偏った巨大単一ディレクトリ (>50% かつ >=64 ファイル) があれば先行 4w 処理してストラグラー防止
                        size_t start_di = 0u;
                        if (dir_batches[0].entries.size() >= 64u && dir_batches[0].entries.size() * 2u > group_cnt) {
                            const uint32_t* ep = dir_batches[0].entries.data();
                            const size_t    ne = dir_batches[0].entries.size();
                            std::atomic<size_t> nk{0u};
                            std::atomic<size_t>* nk_p = &nk;
                            dispatch_apply(std::min((size_t)4u, ne), par_q, ^(size_t /*w*/) {
                                while (true) {
                                    if (first_err_p->load(std::memory_order_relaxed) >= 0) return;
                                    size_t k = nk_p->fetch_add(1u, std::memory_order_relaxed);
                                    if (k >= ne) break;
                                    if (!(*ext_fn_p)(ep[k])) {
                                        int exp = -1; first_err_p->compare_exchange_strong(exp, (int)ep[k]);
                                        return;
                                    }
                                }
                            });
                            start_di = 1u;
                        }
                        const size_t rem_dirs = dir_batches.size() - start_di;
                        if (rem_dirs > 0u && first_err.load(std::memory_order_relaxed) < 0) {
                            const DirBatch* db_p = dir_batches.data();
                            const size_t    ndb  = dir_batches.size();
                            std::atomic<size_t> next_di{start_di};
                            std::atomic<size_t>* ndi_p = &next_di;
                            const size_t nw = std::min((size_t)4u, rem_dirs);
                            dispatch_apply(nw, par_q, ^(size_t /*w*/) {
                                while (true) {
                                    if (first_err_p->load(std::memory_order_relaxed) >= 0) return;
                                    size_t di = ndi_p->fetch_add(1u, std::memory_order_relaxed);
                                    if (di >= ndb) break;
                                    for (uint32_t eidx : db_p[di].entries) {
                                        if (first_err_p->load(std::memory_order_relaxed) >= 0) return;
                                        if (!(*ext_fn_p)(eidx)) {
                                            int exp = -1; first_err_p->compare_exchange_strong(exp, (int)eidx);
                                            return;
                                        }
                                    }
                                }
                            });
                        }
                    } else {
                        const uint32_t* grp_ptr = file_entries.data() + fi;
                        std::atomic<size_t> next_k{0u};
                        std::atomic<size_t>* next_k_p = &next_k;
                        const size_t n_workers = std::min((size_t)4u, group_cnt);
                        dispatch_apply(n_workers, par_q, ^(size_t /*w*/) {
                            while (true) {
                                if (first_err_p->load(std::memory_order_relaxed) >= 0) return;
                                size_t k = next_k_p->fetch_add(1u, std::memory_order_relaxed);
                                if (k >= group_cnt) break;
                                uint32_t eidx = grp_ptr[k];
                                if (!(*ext_fn_p)(eidx)) {
                                    int exp = -1; first_err_p->compare_exchange_strong(exp, (int)eidx);
                                    return;
                                }
                            }
                        });
                    }

                    int eidx = first_err.load();
                    if (eidx >= 0) {
                        last_error = "Parallel file extraction failed: " + dir.entry_path(dir.entries[(size_t)eidx]);
                        ok = false; break;
                    }
                    stats.extracted_bytes += batch_bytes.load();
                    stats.extracted_files += (uint32_t)group_cnt;
                    fi = fj;
                    continue;
                }

                // Path 2A / 2C: 単一大ファイルまたはマルチパックファイル
                // 非共有の連続フルパックはゼロバッファ非同期ストリーミング + APFS F_PREALLOCATE で直展開!
                const AszEntryDesc& en = dir.entries[idx0];
                std::string rel  = dir.entry_path(en);
                std::string full = out_dir + "/" + rel;

                int ofd = asz_open_create_safe(full.c_str(), 0600);
                if (ofd < 0) { last_error = "Cannot create file: " + full; ok = false; break; }
                if (en.raw_size >= 256u * 1024u) hx_preallocate_fd(ofd, en.raw_size);
                FILE* fout = fdopen(ofd, "wb");
                if (!fout) { close(ofd); unlink(full.c_str()); last_error = "fdopen failed: " + full; ok = false; break; }
                setvbuf(fout, nullptr, _IONBF, 0);

                uint32_t file_crc = 0u;
                uint64_t written = 0u;
                uint32_t ei = 0u;
                while (ei < en.num_extents && ok) {
                    const AszExtentDesc& ex0 = dir.extents[en.first_extent + ei];
                    const AszChunkDesc&  ch0 = dir.chunks[ex0.chunk_id];
                    const uint32_t       pid = ch0.pack_id;
                    const AszPackDesc&   pk  = dir.packs[pid];

                    bool cached = cache.contains(pid);
                    if (!cached && ch0.offset_in_pack == 0u && ex0.offset_in_chunk == 0u &&
                        pk.raw_size >= 1024u * 1024u) {
                        uint32_t expect_off = 0u;
                        uint32_t ej = ei;
                        while (ej < en.num_extents && expect_off < pk.raw_size) {
                            const AszExtentDesc& ex = dir.extents[en.first_extent + ej];
                            const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                            if (ch.pack_id != pid || ch.offset_in_pack + ex.offset_in_chunk != expect_off) break;
                            expect_off += ex.length;
                            ej++;
                        }
                        if (expect_off == pk.raw_size && pack_ext_refs[pid] == (ej - ei)) {
                            if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
                            const uint8_t* pb = mapped + pk.file_offset;
                            if (!asz_verify_pack_stream_crc(pb, (size_t)pk.comp_size, pk.pack_crc32c)) {
                                last_error = "Pack CRC32C mismatch (corrupted archive)";
                                ok = false; break;
                            }
                            if (!eng.decompress_core(pb, (size_t)pk.comp_size, nullptr, fout, nullptr, &file_crc)) {
                                last_error = "Streaming pack decompression failed";
                                ok = false; break;
                            }
                            if (sz >= 2048ull * 1024ull * 1024ull) {
                                asz_madvise_dontneed(mapped, (size_t)pk.file_offset, (size_t)(pk.file_offset + pk.comp_size));
                            }
                            stats.packs_decoded++;
                            stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
                            written += pk.raw_size;
                            ei = ej;
                            continue;
                        }
                    }

                    const AszPackLruCache::Slot* pdata = get_decoded_pack(pid);
                    if (!pdata) { ok = false; break; }
                    // 同一 Pack 内の物理連続 Extent 群をラン結合して 1 回のゼロコピー書出へ統合!
                    const uint32_t run_start_off = ch0.offset_in_pack + ex0.offset_in_chunk;
                    uint64_t run_len = 0u;
                    while (ei < en.num_extents) {
                        const AszExtentDesc& ex = dir.extents[en.first_extent + ei];
                        const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                        if (ch.pack_id != pid || (uint64_t)ch.offset_in_pack + ex.offset_in_chunk != (uint64_t)run_start_off + run_len)
                            break;
                        const uint8_t* ptr = pdata->data() + ch.offset_in_pack + ex.offset_in_chunk;
                        uint32_t ecrc = (ex.offset_in_chunk == 0u && ex.length == ch.raw_size)
                                            ? ch.crc32c : hx_crc32c(ptr, ex.length);
                        file_crc = hx_crc32c_combine(file_crc, ecrc, ex.length);
                        run_len += ex.length;
                        ei++;
                    }
                    if (run_len > 0u && fwrite(pdata->data() + run_start_off, 1, (size_t)run_len, fout) != (size_t)run_len) {
                        last_error = "File write failed: " + full; ok = false; break;
                    }
                    written += run_len;
                }

                if (ok) {
                    fchmod(fileno(fout), en.mode & 0777u);
                    asz_set_mtime_ns_fd(fileno(fout), en.mtime_ns);
                }
                if (fclose(fout) != 0) { last_error = "fclose failed: " + full; ok = false; }
                if (!ok) { unlink(full.c_str()); break; }

                if (written != en.raw_size || file_crc != en.file_crc32c) {
                    unlink(full.c_str());
                    last_error = "File integrity mismatch (CRC32C/size): " + rel;
                    ok = false; break;
                }
                stats.extracted_bytes += written;
                stats.extracted_files++;
                fi++;
            }
        }

        // Phase 3: シンボリックリンク復元 (全ファイル展開完了後に実行しリンク経由逸脱を構造的に根絶)
        if (ok) {
            for (uint32_t idx : link_entries) {
                const AszEntryDesc& en = dir.entries[idx];
                std::string full = out_dir + "/" + dir.entry_path(en);
                unlink(full.c_str());
                std::string tgt = dir.entry_target(en);
                if (symlink(tgt.c_str(), full.c_str()) != 0) {
                    last_error = "symlink failed: " + full; ok = false; break;
                }
                stats.extracted_links++;
            }
        }

        // Phase 4: ディレクトリ権限を深い順に復元
        if (ok && !dir_chmods.empty()) {
            std::sort(dir_chmods.begin(), dir_chmods.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
            for (const auto& dm : dir_chmods) {
                chmod(dm.first.c_str(), dm.second);
            }
        }

        munmap(m, sz);
        close(fd);

        stats.elapsed_s = CACurrentMediaTime() - t0;
        if (out_stats) *out_stats = stats;
        return ok;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 5. 単一ファイル直接展開 (`asz d <archive.asz> <out_file>`)
    // ═══════════════════════════════════════════════════════════════════════════
    bool extract_single_file(const std::string& asz_path, const std::string& out_file, AszExtractStats* out_stats = nullptr) {
        last_error.clear();
        CFTimeInterval t0 = CACurrentMediaTime();

        int fd = open(asz_path.c_str(), O_RDONLY);
        if (fd < 0) { last_error = "Cannot open archive: " + asz_path; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); last_error = "fstat failed"; return false; }
        size_t sz = (size_t)st.st_size;
        void* m = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); last_error = "mmap failed"; return false; }
        const uint8_t* mapped = (const uint8_t*)m;

        AszParsedDir dir;
        if (!parse_directory_from_mem(mapped, sz, dir)) {
            munmap(m, sz); close(fd); return false;
        }
        int file_idx = -1;
        for (size_t i = 0u; i < dir.entries.size(); ++i) {
            if (dir.entries[i].entry_type == ASZ_ENTRY_FILE) {
                if (file_idx >= 0) {
                    munmap(m, sz); close(fd);
                    last_error = "Archive contains multiple files; use 'asz x <archive.asz> -C <dir>'";
                    return false;
                }
                file_idx = (int)i;
            }
        }
        if (file_idx < 0) {
            munmap(m, sz); close(fd);
            last_error = "Archive contains no regular files";
            return false;
        }

        const AszEntryDesc& en = dir.entries[file_idx];
        int ofd = asz_open_create_safe(out_file.c_str(), 0644);
        if (ofd < 0) { munmap(m, sz); close(fd); last_error = "Cannot open output file: " + out_file; return false; }
        if (en.raw_size >= 256u * 1024u) hx_preallocate_fd(ofd, en.raw_size);
        FILE* fout = fdopen(ofd, "wb");
        if (!fout) { close(ofd); unlink(out_file.c_str()); munmap(m, sz); close(fd); last_error = "fdopen failed: " + out_file; return false; }
        setvbuf(fout, nullptr, _IONBF, 0);
        maybe_warmup_gpu_decode(eng, dir);

        AszExtractStats stats;
        AszPackLruCache cache;

        // 大単体ファイル (>= 96 MiB かつ >= 4 Pack) のみ 2 スロット非同期書出で Pack 間パイプライン重畳!
        // (小〜中ファイルは単一再利用スロット dec_out_slots[0] のみ使い、追加 16 MiB ページフォルトと RSS 増を回避!)
        const bool           use_interpack_async = (en.raw_size >= 96ull * 1024ull * 1024ull && dir.packs.size() >= 4u);
        dispatch_queue_t     wr_q    = use_interpack_async ? dispatch_queue_create("aplz.d.write", DISPATCH_QUEUE_SERIAL) : nil;
        dispatch_group_t     wr_grp  = use_interpack_async ? dispatch_group_create() : nil;
        dispatch_semaphore_t wr_sem  = use_interpack_async ? dispatch_semaphore_create(2) : nil;
        HxRawBuf             wr_slots[2];
        uint32_t             wr_idx  = 0u;
        std::atomic<bool>    wr_fail{false};
        std::atomic<bool>*   wr_fail_p = &wr_fail;
        bool                 cache_wr_inflight = false;

        auto wait_writes = [&]() {
            if (use_interpack_async) {
                dispatch_group_wait(wr_grp, DISPATCH_TIME_FOREVER);
                cache_wr_inflight = false;
            }
        };

        auto get_pack = [&](uint32_t pid) -> const AszPackLruCache::Slot* {
            if (const auto* hit = cache.find(pid)) return hit;
            const AszPackDesc& pk = dir.packs[pid];
            if (cache_wr_inflight && cache.needs_eviction(pk.raw_size)) {
                wait_writes();
            }
            int victim = cache.prepare_slot(pk.raw_size);
            if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
            const uint8_t* pb = mapped + pk.file_offset;
            if (!asz_verify_pack_stream_crc(pb, (size_t)pk.comp_size, pk.pack_crc32c)) {
                last_error = "Pack CRC32C mismatch"; return nullptr;
            }
            cache.slots[victim].buf.ensure(pk.raw_size);
            size_t dec_sz = 0u;
            if (!cache.slots[victim].buf.data() ||
                !eng.decompress_into(pb, (size_t)pk.comp_size,
                                     cache.slots[victim].buf.data(), pk.raw_size, &dec_sz) ||
                dec_sz != pk.raw_size) {
                last_error = "Pack decompression failed"; return nullptr;
            }
            cache.commit_slot(victim, pid, dec_sz);
            stats.packs_decoded++;
            stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
            return &cache.slots[victim];
        };

        // 連続パック全体を参照する Extent 列は、2 スロット非同期書出 + GF(2) ブロック CRC 結合で Pack 間パイプライン展開!
        uint32_t file_crc = 0u;
        uint64_t written = 0u;
        bool ok = true;
        uint32_t ei = 0u;
        while (ei < en.num_extents && !wr_fail.load(std::memory_order_acquire)) {
            const AszExtentDesc& ex0 = dir.extents[en.first_extent + ei];
            const AszChunkDesc&  ch0 = dir.chunks[ex0.chunk_id];
            const uint32_t       pid = ch0.pack_id;
            const AszPackDesc&   pk  = dir.packs[pid];

            // Pack 全体 [0 .. pk.raw_size) を連続参照し、かつキャッシュ未載なら直接ストリーミング展開
            bool cached = cache.contains(pid);
            if (!cached && ch0.offset_in_pack == 0u && ex0.offset_in_chunk == 0u && pk.raw_size >= 1024u * 1024u) {
                uint32_t expect_off = 0u;
                uint32_t ej = ei;
                while (ej < en.num_extents && expect_off < pk.raw_size) {
                    const AszExtentDesc& ex = dir.extents[en.first_extent + ej];
                    const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                    if (ch.pack_id != pid || ch.offset_in_pack + ex.offset_in_chunk != expect_off) break;
                    expect_off += ex.length;
                    ej++;
                }
                // 後続 Extent で同じ Pack を再参照しない場合のみダイレクトストリーミング (重複参照ありならキャッシュ!)
                if (expect_off == pk.raw_size) {
                    bool reused_later = false;
                    for (uint32_t ek = ej; ek < en.num_extents; ++ek) {
                        if (dir.chunks[dir.extents[en.first_extent + ek].chunk_id].pack_id == pid) {
                            reused_later = true;
                            break;
                        }
                    }
                    if (!reused_later) {
                        if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
                        const uint8_t* pb = mapped + pk.file_offset;
                        if (!asz_verify_pack_stream_crc(pb, (size_t)pk.comp_size, pk.pack_crc32c)) {
                            last_error = "Pack CRC32C mismatch";
                            ok = false; break;
                        }
                        if (use_interpack_async && pk.raw_size <= HeteroEngine::MB_BYTES) {
                            dispatch_semaphore_wait(wr_sem, DISPATCH_TIME_FOREVER);
                            if (wr_fail.load(std::memory_order_acquire)) {
                                dispatch_semaphore_signal(wr_sem);
                                last_error = "Write failed"; ok = false; break;
                            }
                            uint32_t s = wr_idx++ & 1u;
                            wr_slots[s].ensure(pk.raw_size);
                            size_t dec_sz = 0u;
                            if (!wr_slots[s].data() ||
                                !eng.decompress_into(pb, (size_t)pk.comp_size,
                                                     wr_slots[s].data(), pk.raw_size, &dec_sz, nullptr, &file_crc) ||
                                dec_sz != pk.raw_size) {
                                dispatch_semaphore_signal(wr_sem);
                                last_error = "Streaming pack decompression failed";
                                ok = false; break;
                            }
                            const uint8_t* wbuf = wr_slots[s].data();
                            dispatch_group_enter(wr_grp);
                            dispatch_async(wr_q, ^{
                                if (!wr_fail_p->load(std::memory_order_relaxed) &&
                                    !hx_write_all_fd(ofd, wbuf, dec_sz)) {
                                    wr_fail_p->store(true, std::memory_order_release);
                                }
                                dispatch_semaphore_signal(wr_sem);
                                dispatch_group_leave(wr_grp);
                            });
                        } else {
                            // <96 MiB 単体ファイルまたは >16 MiB 大型パックは再利用 dec_out_slots で直展開 (最小 RSS!)
                            wait_writes();
                            if (wr_fail.load(std::memory_order_acquire)) { last_error = "Write failed"; ok = false; break; }
                            if (!eng.decompress_core(pb, (size_t)pk.comp_size, nullptr, fout, nullptr, &file_crc)) {
                                last_error = "Streaming pack decompression failed";
                                ok = false; break;
                            }
                        }
                        if (sz >= 2048ull * 1024ull * 1024ull) {
                            asz_madvise_dontneed(mapped, (size_t)pk.file_offset, (size_t)(pk.file_offset + pk.comp_size));
                        }
                        stats.packs_decoded++;
                        stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
                        written += pk.raw_size;
                        ei = ej;
                        continue;
                    }
                }
            }

            const AszPackLruCache::Slot* pdata = get_pack(pid);
            if (!pdata) { ok = false; break; }
            // 同一 Pack 内の物理連続 Extent 群をラン結合して 1 回のゼロコピー大ブロック非同期書出へ統合!
            const uint32_t run_start_off = ch0.offset_in_pack + ex0.offset_in_chunk;
            uint64_t run_len = 0u;
            while (ei < en.num_extents) {
                const AszExtentDesc& ex = dir.extents[en.first_extent + ei];
                const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                if (ch.pack_id != pid || (uint64_t)ch.offset_in_pack + ex.offset_in_chunk != (uint64_t)run_start_off + run_len)
                    break;
                const uint8_t* ptr = pdata->data() + ch.offset_in_pack + ex.offset_in_chunk;
                uint32_t ecrc = (ex.offset_in_chunk == 0u && ex.length == ch.raw_size)
                                    ? ch.crc32c : hx_crc32c(ptr, ex.length);
                file_crc = hx_crc32c_combine(file_crc, ecrc, ex.length);
                run_len += ex.length;
                ei++;
            }
            if (run_len > 0u) {
                const uint8_t* wbuf = pdata->data() + run_start_off;
                const size_t   wlen = (size_t)run_len;
                if (use_interpack_async && wlen >= 1024u * 1024u) {
                    cache_wr_inflight = true;
                    dispatch_group_enter(wr_grp);
                    dispatch_async(wr_q, ^{
                        if (!wr_fail_p->load(std::memory_order_relaxed) &&
                            !hx_write_all_fd(ofd, wbuf, wlen)) {
                            wr_fail_p->store(true, std::memory_order_release);
                        }
                        dispatch_group_leave(wr_grp);
                    });
                } else {
                    if (use_interpack_async) wait_writes();
                    if (wr_fail.load(std::memory_order_acquire) || !hx_write_all_fd(ofd, wbuf, wlen)) {
                        last_error = "Write failed"; ok = false; break;
                    }
                }
            }
            written += run_len;
        }
        wait_writes();
        if (wr_fail.load(std::memory_order_acquire)) {
            if (last_error.empty()) last_error = "Write failed";
            ok = false;
        }
        if (fclose(fout) != 0) ok = false;
        munmap(m, sz);
        close(fd);

        if (!ok || written != en.raw_size || file_crc != en.file_crc32c) {
            unlink(out_file.c_str());
            if (last_error.empty()) last_error = "File CRC32C mismatch";
            return false;
        }
        stats.extracted_bytes = written;
        stats.extracted_files = 1u;
        stats.elapsed_s       = CACurrentMediaTime() - t0;
        if (out_stats) *out_stats = stats;
        return true;
    }

    // ═══════════════════════════════════════════════════════════════════════════
    // 6. 完全整合性テスト (`aplz t`: ディスク書出なしで全 Pack / Chunk / File 検証)
    // ═══════════════════════════════════════════════════════════════════════════
    bool verify(const std::string& asz_path, AszExtractStats* out_stats = nullptr) {
        last_error.clear();
        CFTimeInterval t0 = CACurrentMediaTime();

        int fd = open(asz_path.c_str(), O_RDONLY);
        if (fd < 0) { last_error = "Cannot open archive: " + asz_path; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0) { close(fd); last_error = "fstat failed"; return false; }
        size_t sz = (size_t)st.st_size;
        void* m = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) { close(fd); last_error = "mmap failed"; return false; }
        const uint8_t* mapped = (const uint8_t*)m;

        AszParsedDir dir;
        if (!parse_directory_from_mem(mapped, sz, dir)) {
            munmap(m, sz); close(fd); return false;
        }

        dispatch_queue_t par_q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        maybe_warmup_gpu_decode(eng, dir);
        AszExtractStats stats;
        AszPackLruCache cache;
        std::vector<uint8_t> pack_verified(dir.packs.size(), 0u);
        std::vector<uint32_t> pack_ext_refs(dir.packs.size(), 0u);
        for (const auto& en : dir.entries) {
            if (en.entry_type != ASZ_ENTRY_FILE) continue;
            for (uint32_t ei = 0u; ei < en.num_extents; ++ei) {
                pack_ext_refs[dir.chunks[dir.extents[en.first_extent + ei].chunk_id].pack_id]++;
            }
        }

        auto get_pack = [&](uint32_t pid) -> const AszPackLruCache::Slot* {
            if (const auto* hit = cache.find(pid)) return hit;
            const AszPackDesc& pk = dir.packs[pid];
            int victim = cache.prepare_slot(pk.raw_size);
            if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
            const uint8_t* pb = mapped + pk.file_offset;
            if (!asz_verify_pack_stream_crc(pb, (size_t)pk.comp_size, pk.pack_crc32c)) {
                last_error = "Pack CRC32C mismatch"; return nullptr;
            }
            cache.slots[victim].buf.ensure(pk.raw_size);
            size_t dec_sz = 0u;
            if (!cache.slots[victim].buf.data() ||
                !eng.decompress_into(pb, (size_t)pk.comp_size,
                                     cache.slots[victim].buf.data(), pk.raw_size, &dec_sz) ||
                dec_sz != pk.raw_size) {
                last_error = "Pack decode failed"; return nullptr;
            }
            cache.commit_slot(victim, pid, dec_sz);
            pack_verified[pid] = 1u;
            stats.packs_decoded++;
            stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
            return &cache.slots[victim];
        };

        // Pack 順にエントリを検証し、各 Pack の復号回数を最小化 (LRU スラッシング完全防止)
        std::vector<uint32_t> order(dir.entries.size());
        for (uint32_t i = 0u; i < dir.entries.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const AszEntryDesc& ea = dir.entries[a];
            const AszEntryDesc& eb = dir.entries[b];
            uint32_t pa = (ea.entry_type == ASZ_ENTRY_FILE && ea.num_extents > 0u)
                              ? dir.chunks[dir.extents[ea.first_extent].chunk_id].pack_id : UINT32_MAX;
            uint32_t pb = (eb.entry_type == ASZ_ENTRY_FILE && eb.num_extents > 0u)
                              ? dir.chunks[dir.extents[eb.first_extent].chunk_id].pack_id : UINT32_MAX;
            return pa < pb;
        });

        bool ok = true;
        for (uint32_t idx : order) {
            const AszEntryDesc& en = dir.entries[idx];
            if (en.entry_type == ASZ_ENTRY_DIR)     { stats.extracted_dirs++;  continue; }
            if (en.entry_type == ASZ_ENTRY_SYMLINK) { stats.extracted_links++; continue; }

            uint32_t file_crc = 0u;
            uint64_t seen = 0u;
            uint32_t ei = 0u;
            while (ei < en.num_extents && ok) {
                const AszExtentDesc& ex0 = dir.extents[en.first_extent + ei];
                const AszChunkDesc&  ch0 = dir.chunks[ex0.chunk_id];
                const uint32_t       pid = ch0.pack_id;
                const AszPackDesc&   pk  = dir.packs[pid];

                // 非共有の単一フルチャンク Pack はゼロメモリ確保のストリーミング検証!
                bool cached = cache.contains(pid);
                if (!cached && pack_ext_refs[pid] == 1u &&
                    ch0.offset_in_pack == 0u && ex0.offset_in_chunk == 0u &&
                    ex0.length == pk.raw_size && ch0.raw_size == pk.raw_size &&
                    pk.raw_size >= 1024u * 1024u) {
                    if (pk.comp_size >= 1024u * 1024u) hx_advise_read_fd(fd, pk.file_offset, pk.comp_size);
                    const uint8_t* pb = mapped + pk.file_offset;
                    if (!asz_verify_pack_stream_crc(pb, (size_t)pk.comp_size, pk.pack_crc32c)) {
                        last_error = "Pack CRC32C mismatch"; ok = false; break;
                    }
                    uint32_t pack_raw_crc = 0u;
                    if (!eng.decompress_core(pb, (size_t)pk.comp_size, nullptr, nullptr, nullptr, &pack_raw_crc)) {
                        last_error = "Pack decode failed"; ok = false; break;
                    }
                    if (pack_raw_crc != ch0.crc32c) {
                        last_error = "Chunk CRC32C mismatch"; ok = false; break;
                    }
                    file_crc = hx_crc32c_combine(file_crc, pack_raw_crc, pk.raw_size);
                    seen += pk.raw_size;
                    pack_verified[pid] = 1u;
                    stats.packs_decoded++;
                    stats.blocks_decoded += (pk.raw_size + HX_BLOCK_SIZE - 1u) / HX_BLOCK_SIZE;
                    ei++;
                    continue;
                }

                // 同一 Pack 内の連続 Extent 群をまとめて全コア並列 Chunk CRC 検証 + GF(2) 結合!
                const AszPackLruCache::Slot* pdata = get_pack(pid);
                if (!pdata) { ok = false; break; }
                uint32_t ej = ei + 1u;
                while (ej < en.num_extents &&
                       dir.chunks[dir.extents[en.first_extent + ej].chunk_id].pack_id == pid) {
                    ej++;
                }
                uint32_t cnt = ej - ei;
                const uint8_t* pbytes = pdata->data();
                if (cnt >= 8u) {
                    std::vector<uint32_t> ecrcs(cnt);
                    uint32_t* ec_p = ecrcs.data();
                    const AszExtentDesc* ex_base = &dir.extents[en.first_extent + ei];
                    const AszChunkDesc*  ch_arr  = dir.chunks.data();
                    std::atomic<bool> chunk_ok{true};
                    std::atomic<bool>* chunk_ok_p = &chunk_ok;
                    dispatch_apply(cnt, par_q, ^(size_t k) {
                        const AszExtentDesc& ex = ex_base[k];
                        const AszChunkDesc&  ch = ch_arr[ex.chunk_id];
                        const uint8_t* cptr = pbytes + ch.offset_in_pack;
                        uint32_t ccrc = hx_crc32c(cptr, ch.raw_size);
                        if (ccrc != ch.crc32c) { chunk_ok_p->store(false, std::memory_order_relaxed); return; }
                        ec_p[k] = (ex.offset_in_chunk == 0u && ex.length == ch.raw_size)
                                      ? ccrc : hx_crc32c(cptr + ex.offset_in_chunk, ex.length);
                    });
                    if (!chunk_ok.load()) { last_error = "Chunk CRC32C mismatch"; ok = false; break; }
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        uint32_t elen = ex_base[k].length;
                        file_crc = hx_crc32c_combine(file_crc, ecrcs[k], elen);
                        seen += elen;
                    }
                } else {
                    for (uint32_t k = ei; k < ej; ++k) {
                        const AszExtentDesc& ex = dir.extents[en.first_extent + k];
                        const AszChunkDesc&  ch = dir.chunks[ex.chunk_id];
                        const uint8_t* cptr = pbytes + ch.offset_in_pack;
                        uint32_t ccrc = hx_crc32c(cptr, ch.raw_size);
                        if (ccrc != ch.crc32c) { last_error = "Chunk CRC32C mismatch"; ok = false; break; }
                        uint32_t ecrc = (ex.offset_in_chunk == 0u && ex.length == ch.raw_size)
                                            ? ccrc : hx_crc32c(cptr + ex.offset_in_chunk, ex.length);
                        file_crc = hx_crc32c_combine(file_crc, ecrc, ex.length);
                        seen += ex.length;
                    }
                }
                ei = ej;
            }
            if (!ok) break;
            if (seen != en.raw_size || file_crc != en.file_crc32c) {
                last_error = "File CRC32C mismatch: " + dir.entry_path(en);
                ok = false; break;
            }
            stats.extracted_bytes += seen;
            stats.extracted_files++;
        }

        // どのファイルからも未参照のパックが残っていれば念のため検証
        for (uint32_t pid = 0u; pid < dir.packs.size() && ok; ++pid) {
            if (!pack_verified[pid] && !get_pack(pid)) ok = false;
        }

        munmap(m, sz);
        close(fd);
        stats.elapsed_s = CACurrentMediaTime() - t0;
        if (out_stats) *out_stats = stats;
        return ok;
    }
};
