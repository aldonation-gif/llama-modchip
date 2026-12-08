#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-io.h"

#include "ggml-alloc.h"

#include <cstdlib>
#include <set>
#include <stdexcept>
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
#    define LLAMA_MEMORY_LAZY_WIN32
#elif defined(__has_include)
#    if __has_include(<unistd.h>)
#        include <unistd.h>
#        if defined(_POSIX_MAPPED_FILES)
#            include <sys/mman.h>
#            if defined(MAP_ANONYMOUS) && defined(MAP_FIXED)
#                define LLAMA_MEMORY_LAZY_MMAP
#            endif
#        endif
#    endif
#endif

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_lazy_region
//

llama_memory_lazy_region::llama_memory_lazy_region(size_t size) : size(size) {
#if defined(LLAMA_MEMORY_LAZY_WIN32)
    ptr = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(LLAMA_MEMORY_LAZY_MMAP)
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ptr = p == MAP_FAILED ? nullptr : p;
#endif
}

llama_memory_lazy_region::~llama_memory_lazy_region() {
    if (ptr == nullptr) {
        return;
    }
#if defined(LLAMA_MEMORY_LAZY_WIN32)
    VirtualFree(ptr, 0, MEM_RELEASE);
#elif defined(LLAMA_MEMORY_LAZY_MMAP)
    munmap(ptr, size);
#endif
}

void llama_memory_lazy_region::zero() {
#if defined(LLAMA_MEMORY_LAZY_WIN32)
    // decommit + commit: the pages are demand-zero again
    if (!VirtualFree(ptr, size, MEM_DECOMMIT) || VirtualAlloc(ptr, size, MEM_COMMIT, PAGE_READWRITE) != ptr) {
        GGML_ABORT("failed to reset lazy memory pages");
    }
#elif defined(LLAMA_MEMORY_LAZY_MMAP)
    // a fixed anonymous mapping replaces the old pages with zero pages
    if (mmap(ptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != ptr) {
        GGML_ABORT("failed to reset lazy memory pages");
    }
#else
    GGML_ABORT("lazy memory is not supported on this platform");
#endif
}

// MODCHIP_KV_LAZY: unset = default (on for Windows, off elsewhere), 0 = off, 1 or 2 = CPU memory buffers use OS zero pages
static bool llama_memory_lazy_enabled() {
    static const bool enabled = [] {
#if defined(LLAMA_MEMORY_LAZY_WIN32) || defined(LLAMA_MEMORY_LAZY_MMAP)
        const char * e = getenv("MODCHIP_KV_LAZY");
#    if defined(LLAMA_MEMORY_LAZY_WIN32)
        const bool def = true;
#    else
        const bool def = false;
#    endif
        const bool on = (e != nullptr && e[0] != '\0') ? atoi(e) > 0 : def;
#else
        const bool on = false;
#endif
        if (on) {
            LLAMA_LOG_INFO("llama_memory_lazy_enabled: MODCHIP_KV_LAZY: memory buffers use OS zero pages, RAM grows with the cells in use\n");
        }
        return on;
    }();
    return enabled;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    if (!no_alloc && buft == ggml_backend_cpu_buffer_type() && llama_memory_lazy_enabled()) {
        // same layout as ggml_backend_alloc_ctx_tensors_from_buft (one CPU buffer), but on OS zero pages and without memset
        const size_t size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        auto region = size > 0 ? std::make_unique<llama_memory_lazy_region>(size) : nullptr;
        if (region && region->ptr != nullptr) {
            ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(region->ptr, size));
            ggml_tallocr talloc = ggml_tallocr_new(buf.get());
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                enum ggml_status status = GGML_STATUS_SUCCESS;
                if (t->data == nullptr && t->view_src == nullptr) {
                    status = ggml_tallocr_alloc(&talloc, t);
                } else if (t->view_src != nullptr && t->buffer == nullptr) {
                    status = ggml_backend_view_init(t);
                }
                if (status != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error(std::string("failed to allocate lazy buffer for ") + name);
                }
            }
            ggml_backend_buffer_t res = buf.get();
            lazy.emplace_back(res, std::move(region));
            bufs.emplace_back(std::move(ctx), std::move(buf));
            return res;
        }
        LLAMA_LOG_WARN("%s: MODCHIP_KV_LAZY: OS allocation of %zu bytes failed for %s, using a normal buffer\n", __func__, size, name);
    }

    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

void llama_memory_bufs::clear_data() {
    for (auto & [_, buf] : bufs) {
        llama_memory_lazy_region * region = nullptr;
        for (auto & [lbuf, r] : lazy) {
            if (lbuf == buf.get()) {
                region = r.get();
                break;
            }
        }
        if (region != nullptr) {
            region->zero();
        } else {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
