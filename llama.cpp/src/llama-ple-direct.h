#pragma once

// modchip: read the rows of a lazy PLE table straight from the file.
// mmap keeps every touched page in the working set, where single-use PLE pages push out the expert weights.
// Here only the sectors that hold the rows are read (unbuffered overlapped I/O on Windows, pread elsewhere),
// a small cache keeps raw rows of repeated n-grams, and to_float (the one CPU get_rows uses) gives identical values.
// MODCHIP_PLE_DIRECT_IO=0 keeps mmap + prefetch; MODCHIP_PLE_CACHE_MB sets the row cache (default 64, 0 = off).
// On Windows the missed rows are paged in through the model's own mapping instead of ReadFile (see gather_mapped),
// MODCHIP_PLE_MAPPED=0 keeps the unbuffered ReadFile path.

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-mmap.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <unistd.h>
#endif

static inline bool llama_ple_direct_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("MODCHIP_PLE_DIRECT_IO");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

struct llama_ple_reader {
    static constexpr size_t ALIGN = 4096; // a multiple of every sector size in use, and the page size
    static constexpr int    QD    = 64;   // reads in flight; WaitForMultipleObjects caps a wait at 64 handles

    ggml_type       type;
    int64_t         ne0;
    int64_t         n_rows;
    size_t          row_bytes;
    size_t          base; // file offset of row 0
    ggml_to_float_t to_float;

    bool ok = false;

    std::mutex mtx;

    // direct-mapped cache of raw rows
    size_t               n_slots = 0;
    uint32_t             slot_shift = 32;
    std::vector<int32_t> tag;
    std::vector<uint8_t> cache;

    // scratch, reused across calls
    std::vector<uint8_t> raw;
    std::vector<size_t>  miss;

    const uint8_t * map_base = nullptr; // the table in the model's mapping (Windows mapped gather), or null

    uint8_t * io_buf = nullptr; // QD slots of 2*ALIGN, ALIGN-aligned: a row can straddle one sector boundary

    uint64_t n_req = 0, n_hit = 0, n_io = 0, bytes_io = 0;

#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    HANDLE ev[QD] = {};
#else
    int fd = -1;
#endif

    llama_ple_reader(const std::string & path, size_t offs, const ggml_tensor * t)
        : type(t->type), ne0(t->ne[0]), n_rows(t->ne[1]), row_bytes(t->nb[1]), base(offs),
          to_float(ggml_get_type_traits(t->type)->to_float) {
        if (!to_float || row_bytes == 0 || row_bytes > ALIGN || t->nb[1] != ggml_row_size(t->type, t->ne[0])) {
            return;
        }

#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(wlen > 0 ? wlen : 0, L'\0');
        if (wlen <= 0 || !MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen)) {
            return;
        }
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            LLAMA_LOG_WARN("%s: cannot open %s for direct PLE reads (error %lu), using mmap\n",
                    __func__, path.c_str(), GetLastError());
            return;
        }
        for (int k = 0; k < QD; ++k) {
            ev[k] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!ev[k]) {
                return;
            }
        }
        io_buf = (uint8_t *) VirtualAlloc(nullptr, (size_t) QD * 2 * ALIGN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            LLAMA_LOG_WARN("%s: cannot open %s for direct PLE reads, using mmap\n", __func__, path.c_str());
            return;
        }
#    if defined(POSIX_FADV_RANDOM)
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#    endif
        void * p = nullptr;
        io_buf = posix_memalign(&p, ALIGN, (size_t) QD * 2 * ALIGN) == 0 ? (uint8_t *) p : nullptr;
#endif
        if (!io_buf) {
            return;
        }

        size_t cache_mb = 64;
        if (const char * e = getenv("MODCHIP_PLE_CACHE_MB")) {
            cache_mb = (size_t) strtoull(e, nullptr, 10);
        }
        const size_t want = cache_mb * 1024 * 1024 / row_bytes;
        if (want >= 1024) {
            n_slots = 1;
            slot_shift = 32;
            while (n_slots * 2 <= want && slot_shift > 1) {
                n_slots *= 2;
                slot_shift--;
            }
            tag.assign(n_slots, -1);
            cache.resize(n_slots * row_bytes);
        }

#if defined(_WIN32)
        {
            const char * e = getenv("MODCHIP_PLE_MAPPED");
            if (!(e && atoi(e) == 0) && t->data && t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                map_base = (const uint8_t *) t->data;
            }
        }
#endif

        ok = true;
        LLAMA_LOG_INFO("%s: direct PLE reads from %s (%" PRId64 " rows x %zu B, row cache %zu rows = %.1f MiB, %s)\n",
                __func__, path.c_str(), n_rows, row_bytes, n_slots, n_slots * row_bytes / (1024.0 * 1024.0),
                map_base ? "paged in through the mapping" : "unbuffered reads");
    }

    ~llama_ple_reader() {
        if (n_req > 0) {
            LLAMA_LOG_INFO("%s: PLE rows requested %" PRIu64 ", cache hits %" PRIu64 " (%.1f%%), reads %" PRIu64 " (%.1f MiB)\n",
                    __func__, n_req, n_hit, 100.0 * n_hit / n_req, n_io, bytes_io / (1024.0 * 1024.0));
        }
#if defined(_WIN32)
        for (HANDLE e : ev) {
            if (e) {
                CloseHandle(e);
            }
        }
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
        if (io_buf) {
            VirtualFree(io_buf, 0, MEM_RELEASE);
        }
#else
        if (fd >= 0) {
            close(fd);
        }
        free(io_buf);
#endif
    }

    llama_ple_reader(const llama_ple_reader &) = delete;
    llama_ple_reader & operator=(const llama_ple_reader &) = delete;

    size_t slot_of(int32_t r) const {
        return (size_t) (((uint32_t) r * 2654435761u) >> slot_shift);
    }

    // gather rows[0..n) as f32 into out[n][ne0]; false on a bad row index or an I/O error
    bool gather(const int32_t * rows, size_t n, float * out) {
        return gather_impl(rows, n, out);
    }

    // modchip: read the rows that miss into the row cache only (no output, not counted as requests), so that a later
    // gather of the same rows hits; the rows are a guess (the next ubatch of a prefill), a wrong one costs only reads
    bool prefetch(const int32_t * rows, size_t n) {
        return n_slots == 0 || gather_impl(rows, n, nullptr);
    }

private:
    bool gather_impl(const int32_t * rows, size_t n, float * out) {
        std::lock_guard<std::mutex> lock(mtx);

        raw.resize(n * row_bytes);
        miss.clear();

        for (size_t i = 0; i < n; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= n_rows) {
                return false;
            }
            if (n_slots) {
                const size_t s = slot_of(r);
                if (tag[s] == r) {
                    if (out) {
                        memcpy(raw.data() + i * row_bytes, cache.data() + s * row_bytes, row_bytes);
                        n_hit++;
                    }
                    continue;
                }
            }
            miss.push_back(i);
        }
        if (out) {
            n_req += n;
        }

        // nearby rows share sectors, so sort the misses and read each sector span once
        std::sort(miss.begin(), miss.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });

#if defined(_WIN32)
        if (map_base) {
            gather_mapped(rows);
            for (size_t i = 0; out && i < n; ++i) {
                to_float(raw.data() + i * row_bytes, out + i * ne0, ne0);
            }
            return true;
        }
#endif

        struct span { size_t first; size_t len; };
        span spans[QD];

        size_t m = 0;
        while (m < miss.size()) {
            // collect up to QD distinct spans and the misses they cover
            int    n_spans = 0;
            size_t m_end   = m;
            while (m_end < miss.size()) {
                const size_t fo    = base + (size_t) rows[miss[m_end]] * row_bytes;
                const size_t first = fo / ALIGN * ALIGN;
                const size_t last  = (fo + row_bytes + ALIGN - 1) / ALIGN * ALIGN;
                if (n_spans > 0 && spans[n_spans - 1].first == first && spans[n_spans - 1].len >= last - first) {
                    m_end++;
                    continue;
                }
                if (n_spans > 0 && first < spans[n_spans - 1].first + spans[n_spans - 1].len) {
                    // starts inside the previous span but runs past it: widen that span (it still fits a slot)
                    const size_t lo = spans[n_spans - 1].first;
                    if (last - lo <= 2 * ALIGN) {
                        spans[n_spans - 1].len = last - lo;
                        m_end++;
                        continue;
                    }
                }
                if (n_spans == QD) {
                    break;
                }
                spans[n_spans++] = { first, last - first };
                m_end++;
            }

            if (!read_spans(spans, n_spans)) {
                return false;
            }

            // copy each miss out of the span that holds it, and cache it
            int k = 0;
            for (size_t j = m; j < m_end; ++j) {
                const size_t i  = miss[j];
                const size_t fo = base + (size_t) rows[i] * row_bytes;
                while (k < n_spans && fo + row_bytes > spans[k].first + spans[k].len) {
                    k++;
                }
                if (k == n_spans || fo < spans[k].first) {
                    return false;
                }
                const uint8_t * src = io_buf + (size_t) k * 2 * ALIGN + (fo - spans[k].first);
                memcpy(raw.data() + i * row_bytes, src, row_bytes);
                if (n_slots) {
                    const size_t s = slot_of(rows[i]);
                    tag[s] = rows[i];
                    memcpy(cache.data() + s * row_bytes, src, row_bytes);
                }
            }
            m = m_end;
        }

        for (size_t i = 0; out && i < n; ++i) {
            to_float(raw.data() + i * row_bytes, out + i * ne0, ne0);
        }
        return true;
    }

#if defined(_WIN32)
    // The missed rows (sorted by row) are paged in through the model's own mapping of the file. While a mapped view
    // of the file exists, unbuffered ReadFile requests on it complete one at a time (measured 8.5k IOPS at any queue
    // depth, 50-95k with no view), while one PrefetchVirtualMemory call keeps all the page reads in flight together.
    // The thread reads them at low memory priority and drops them from the working set after the copy, so these
    // single-use pages sit at the front of the standby list and are reused before the model weights.
    void gather_mapped(const int32_t * rows) {
        const size_t page = ALIGN;

        MEMORY_PRIORITY_INFORMATION prev = {};
        const bool have_prev = GetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &prev, sizeof(prev));
        MEMORY_PRIORITY_INFORMATION low = {};
        low.MemoryPriority = MEMORY_PRIORITY_LOW;
        SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &low, sizeof(low));

        llama_memory_ranges mr;
        mr.reserve(miss.size());
        for (size_t i : miss) {
            mr.push_back({ map_base + (size_t) rows[i] * row_bytes, row_bytes });
        }
        llama_prefetch(std::move(mr));

        for (size_t i : miss) {
            const uint8_t * src = map_base + (size_t) rows[i] * row_bytes;
            memcpy(raw.data() + i * row_bytes, src, row_bytes);
            if (n_slots) {
                const size_t s = slot_of(rows[i]);
                tag[s] = rows[i];
                memcpy(cache.data() + s * row_bytes, src, row_bytes);
            }
        }

        // VirtualUnlock on pages that are not locked removes them from the working set; contiguous pages in one call
        uintptr_t run0 = 0, run1 = 0; // [run0, run1) pages not yet released
        for (size_t i : miss) {
            const uintptr_t a  = (uintptr_t) (map_base + (size_t) rows[i] * row_bytes);
            const uintptr_t p0 = a / page * page;
            const uintptr_t p1 = (a + row_bytes + page - 1) / page * page;
            if (run1 != 0 && p0 <= run1) {
                run1 = std::max(run1, p1);
                continue;
            }
            if (run1 != 0) {
                VirtualUnlock((LPVOID) run0, run1 - run0);
            }
            run0 = p0;
            run1 = p1;
        }
        if (run1 != 0) {
            VirtualUnlock((LPVOID) run0, run1 - run0);
        }

        if (have_prev) {
            SetThreadInformation(GetCurrentThread(), ThreadMemoryPriority, &prev, sizeof(prev));
        }
        n_io     += miss.size();
        bytes_io += miss.size() * row_bytes;
    }
#endif

    template <typename S>
    bool read_spans(const S * spans, int n_spans) {
#if defined(_WIN32)
        OVERLAPPED ov[QD];
        for (int k = 0; k < n_spans; ++k) {
            memset(&ov[k], 0, sizeof(ov[k]));
            ov[k].Offset     = (DWORD) (spans[k].first & 0xFFFFFFFFull);
            ov[k].OffsetHigh = (DWORD) (spans[k].first >> 32);
            ov[k].hEvent     = ev[k];
            ResetEvent(ev[k]);
            if (!ReadFile(h, io_buf + (size_t) k * 2 * ALIGN, (DWORD) spans[k].len, nullptr, &ov[k]) &&
                    GetLastError() != ERROR_IO_PENDING) {
                // let the reads already issued land in io_buf before it is reused
                for (int j = 0; j < k; ++j) {
                    DWORD got = 0;
                    GetOverlappedResult(h, &ov[j], &got, TRUE);
                }
                LLAMA_LOG_ERROR("%s: ReadFile failed (error %lu)\n", __func__, GetLastError());
                return false;
            }
        }
        bool good = true;
        for (int k = 0; k < n_spans; ++k) {
            DWORD got = 0;
            // a read at the end of the file returns short, which is fine as long as the rows are inside it
            if (!GetOverlappedResult(h, &ov[k], &got, TRUE) && GetLastError() != ERROR_HANDLE_EOF) {
                good = false;
            }
            bytes_io += got;
        }
        n_io += n_spans;
        if (!good) {
            LLAMA_LOG_ERROR("%s: overlapped PLE read failed (error %lu)\n", __func__, GetLastError());
        }
        return good;
#else
        for (int k = 0; k < n_spans; ++k) {
            const ssize_t got = pread(fd, io_buf + (size_t) k * 2 * ALIGN, spans[k].len, (off_t) spans[k].first);
            if (got <= 0) {
                LLAMA_LOG_ERROR("%s: pread failed\n", __func__);
                return false;
            }
            bytes_io += (uint64_t) got;
        }
        n_io += n_spans;
        return true;
#endif
    }
};

// the reader of a model's lazy PLE table, created on first use; null when direct reads are off or unavailable
static inline llama_ple_reader * llama_ple_reader_get(
        std::shared_ptr<llama_ple_reader> & slot, const std::string & path, size_t offs, const ggml_tensor * t) {
    if (!llama_ple_direct_enabled() || path.empty() || !t) {
        return nullptr;
    }
    static std::mutex init_mtx;
    std::lock_guard<std::mutex> lock(init_mtx);
    if (!slot) {
        slot = std::make_shared<llama_ple_reader>(path, offs, t);
    }
    return slot->ok ? slot.get() : nullptr;
}
