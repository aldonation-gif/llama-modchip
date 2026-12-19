#pragma once

// Self-contained mutual challenge-response authentication (HMAC-SHA256, RFC 2104 / FIPS 180-4)
// and fail-closed bind/token validation for llama-modchip hardened ggml-rpc.
//
// Zero external cryptographic library dependencies (works identically across Linux, macOS,
// Windows, and PORTABLE_STATIC=1 builds).

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <bcrypt.h>
#  pragma comment(lib, "bcrypt.lib")
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__)
#    include <sys/random.h>
#  endif
#endif

namespace modchip_rpc_auth {

static constexpr size_t  NONCE_SIZE           = 32;
static constexpr size_t  TAG_SIZE             = 32;
static constexpr size_t  MIN_TOKEN_LEN        = 32;
static constexpr size_t  MAX_TOKEN_FILE_BYTES = 4096;
static constexpr uint8_t PROTO_VERSION        = 1;
static constexpr int     HANDSHAKE_TIMEOUT_MS = 5000;
static constexpr uint8_t AUTH_MAGIC[4]        = { 'M', 'R', 'P', 'A' };

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bit_len_  = 0;
        buf_len_  = 0;
    }

    void update(const uint8_t * data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                transform(buf_);
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void update(const char * data, size_t len) {
        update(reinterpret_cast<const uint8_t *>(data), len);
    }

    void final(uint8_t out[32]) {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            while (buf_len_ < 64) {
                buf_[buf_len_++] = 0x00u;
            }
            transform(buf_);
            buf_len_ = 0;
        }
        while (buf_len_ < 56) {
            buf_[buf_len_++] = 0x00u;
        }
        for (int i = 7; i >= 0; --i) {
            buf_[56 + (7 - i)] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        }
        transform(buf_);

        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[i * 4 + 2] = static_cast<uint8_t>((state_[i] >>  8) & 0xffu);
            out[i * 4 + 3] = static_cast<uint8_t>((state_[i] >>  0) & 0xffu);
        }
        secure_zero(buf_, sizeof(buf_));
        secure_zero(state_, sizeof(state_));
        buf_len_ = 0;
        bit_len_ = 0;
    }

    static void secure_zero(void * ptr, size_t len) {
        volatile uint8_t * p = reinterpret_cast<volatile uint8_t *>(ptr);
        while (len--) {
            *p++ = 0;
        }
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) <<  8) |
                   (static_cast<uint32_t>(block[i * 4 + 3]) <<  0);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t s1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
        secure_zero(w, sizeof(w));
    }

    uint32_t state_[8];
    uint64_t bit_len_ = 0;
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
};

struct ScopedSecret {
    std::string value;

    ScopedSecret() = default;
    explicit ScopedSecret(std::string s) : value(std::move(s)) {}
    ~ScopedSecret() { wipe(); }
    ScopedSecret(const ScopedSecret &) = default;
    ScopedSecret & operator=(const ScopedSecret & other) {
        if (this != &other) {
            wipe();
            value = other.value;
        }
        return *this;
    }
    ScopedSecret(ScopedSecret && other) noexcept : value(std::move(other.value)) { other.value.clear(); }
    ScopedSecret & operator=(ScopedSecret && other) noexcept {
        if (this != &other) {
            wipe();
            value = std::move(other.value);
            other.value.clear();
        }
        return *this;
    }

    void wipe() {
        if (!value.empty()) {
            Sha256::secure_zero(&value[0], value.size());
            value.clear();
        }
    }
    bool empty() const { return value.empty(); }
};

// ---------------------------------------------------------------------------
// RFC 2104 HMAC-SHA256 & C++20-Clean Constant-Time Compare
// ---------------------------------------------------------------------------
inline void hmac_sha256(const uint8_t * key, size_t key_len,
                        const uint8_t * msg, size_t msg_len,
                        uint8_t out[32]) {
    uint8_t k_block[64];
    std::memset(k_block, 0, sizeof(k_block));
    if (key_len > 64) {
        Sha256 h;
        h.update(key, key_len);
        h.final(k_block);
    } else if (key_len > 0) {
        std::memcpy(k_block, key, key_len);
    }

    uint8_t ipad[64];
    uint8_t opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = k_block[i] ^ 0x36u;
        opad[i] = k_block[i] ^ 0x5cu;
    }

    uint8_t inner_digest[32];
    Sha256 inner;
    inner.update(ipad, 64);
    if (msg_len > 0) {
        inner.update(msg, msg_len);
    }
    inner.final(inner_digest);

    Sha256 outer;
    outer.update(opad, 64);
    outer.update(inner_digest, 32);
    outer.final(out);

    Sha256::secure_zero(k_block, sizeof(k_block));
    Sha256::secure_zero(ipad, sizeof(ipad));
    Sha256::secure_zero(opad, sizeof(opad));
    Sha256::secure_zero(inner_digest, sizeof(inner_digest));
}

inline bool ct_memeq(const uint8_t * a, const uint8_t * b, size_t n) {
    uint8_t acc = 0;
    const volatile uint8_t * va = a;
    const volatile uint8_t * vb = b;
    for (size_t i = 0; i < n; ++i) {
        acc = static_cast<uint8_t>(acc | static_cast<uint8_t>(va[i] ^ vb[i]));
    }
    return acc == 0;
}

// ---------------------------------------------------------------------------
// OS CSPRNG
// ---------------------------------------------------------------------------
inline bool fill_random_bytes(uint8_t * out, size_t n) {
#ifdef _WIN32
    return BCryptGenRandom(nullptr, out, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(out, n);
    return true;
#else
    size_t done = 0;
#  if defined(__linux__)
    while (done < n) {
        ssize_t r = getrandom(out + done, n - done, 0);
        if (r > 0) {
            done += static_cast<size_t>(r);
            continue;
        }
        if (r < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    if (done == n) {
        return true;
    }
#  endif
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    while (done < n) {
        ssize_t r = read(fd, out + done, n - done);
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            close(fd);
            return false;
        }
    }
    close(fd);
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Strict Loopback Classifier (Fail-Closed, Aligned with Python ipaddress)
// ---------------------------------------------------------------------------
inline bool parse_canonical_ipv4(const std::string & s, uint8_t octets[4]) {
    size_t pos = 0;
    for (int part = 0; part < 4; ++part) {
        if (pos >= s.size()) return false;
        const size_t start = pos;
        int val = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            val = val * 10 + (s[pos] - '0');
            if (val > 255) return false;
            ++pos;
        }
        const size_t digits = pos - start;
        if (digits == 0 || digits > 3) return false;
        // Reject leading zeros (e.g., "0127" or "00") to avoid octal/non-canonical ambiguity
        if (digits > 1 && s[start] == '0') return false;
        octets[part] = static_cast<uint8_t>(val);
        if (part < 3) {
            if (pos >= s.size() || s[pos] != '.') return false;
            ++pos;
        }
    }
    return pos == s.size();
}

inline bool is_loopback_host(const std::string & raw_host) {
    std::string h;
    size_t start = 0;
    while (start < raw_host.size() && std::isspace(static_cast<unsigned char>(raw_host[start]))) {
        ++start;
    }
    size_t end = raw_host.size();
    while (end > start && std::isspace(static_cast<unsigned char>(raw_host[end - 1]))) {
        --end;
    }
    h.reserve(end - start);
    for (size_t i = start; i < end; ++i) {
        h.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw_host[i]))));
    }
    if (h == "localhost" || h == "localhost.") {
        return true;
    }
    if (h.size() >= 2 && h.front() == '[' && h.back() == ']') {
        h = h.substr(1, h.size() - 2);
        if (h.find(':') == std::string::npos) {
            return false;
        }
    }
    if (h.find(':') != std::string::npos) {
        // Strip optional IPv6 zone id
        const size_t pct = h.find('%');
        if (pct != std::string::npos) {
            h = h.substr(0, pct);
        }
        if (h == "::1" || h == "0:0:0:0:0:0:0:1" || h == "0000:0000:0000:0000:0000:0000:0000:0001") {
            return true;
        }
        // IPv4-mapped IPv6 loopback (::ffff:127.x.y.z)
        static const std::string mapped_prefix = "::ffff:";
        if (h.size() > mapped_prefix.size() && h.compare(0, mapped_prefix.size(), mapped_prefix) == 0) {
            uint8_t octets[4];
            return parse_canonical_ipv4(h.substr(mapped_prefix.size()), octets) && octets[0] == 127;
        }
        return false;
    }
    uint8_t octets[4];
    return parse_canonical_ipv4(h, octets) && octets[0] == 127;
}

// ---------------------------------------------------------------------------
// Fail-Closed Token Loader (ENV or 0600 Regular File, FIFO/Symlink/Size Safe)
// ---------------------------------------------------------------------------
inline std::string trim_token(const std::string & s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

inline bool read_token_file(const std::string & path, std::string & out_token, std::string & out_err) {
    out_token.clear();
#ifndef _WIN32
    int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#  ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#  endif
    int fd = open(path.c_str(), flags);
    if (fd < 0) {
        out_err = "cannot open RPC auth token file '" + path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st = {};
    if (fstat(fd, &st) != 0) {
        out_err = "cannot stat RPC auth token file '" + path + "': " + std::strerror(errno);
        close(fd);
        return false;
    }
    if (!S_ISREG(st.st_mode)) {
        out_err = "RPC auth token file '" + path + "' must be a regular file";
        close(fd);
        return false;
    }
    if ((st.st_mode & 0077) != 0) {
        out_err = "RPC auth token file '" + path + "' has insecure permissions (must be chmod 0600)";
        close(fd);
        return false;
    }
    if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > MAX_TOKEN_FILE_BYTES) {
        out_err = "RPC auth token file '" + path + "' has invalid size";
        close(fd);
        return false;
    }
    std::string raw(MAX_TOKEN_FILE_BYTES + 1, '\0');
    size_t done = 0;
    while (done < raw.size()) {
        ssize_t r = read(fd, &raw[done], raw.size() - done);
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            out_err = "error reading RPC auth token file '" + path + "': " + std::strerror(errno);
            Sha256::secure_zero(&raw[0], raw.size());
            close(fd);
            return false;
        }
    }
    close(fd);
    if (done == 0 || done > MAX_TOKEN_FILE_BYTES) {
        Sha256::secure_zero(&raw[0], raw.size());
        out_err = "RPC auth token file '" + path + "' exceeds maximum allowed size";
        return false;
    }
    raw.resize(done);
#else
    DWORD attrs = GetFileAttributesA(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        out_err = "cannot access RPC auth token file '" + path + "'";
        return false;
    }
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0 || (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        out_err = "RPC auth token file '" + path + "' must be a regular non-reparse file";
        return false;
    }
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        out_err = "cannot open RPC auth token file '" + path + "'";
        return false;
    }
    LARGE_INTEGER fsz = {};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0 || static_cast<uint64_t>(fsz.QuadPart) > MAX_TOKEN_FILE_BYTES) {
        CloseHandle(h);
        out_err = "RPC auth token file '" + path + "' has invalid size";
        return false;
    }
    std::string raw(static_cast<size_t>(fsz.QuadPart), '\0');
    DWORD got = 0;
    const BOOL ok_rd = ReadFile(h, &raw[0], static_cast<DWORD>(raw.size()), &got, nullptr);
    CloseHandle(h);
    if (!ok_rd || got == 0) {
        Sha256::secure_zero(&raw[0], raw.size());
        out_err = "failed reading RPC auth token file '" + path + "'";
        return false;
    }
    raw.resize(got);
#endif
    out_token = trim_token(raw);
    if (!raw.empty()) {
        Sha256::secure_zero(&raw[0], raw.size());
    }
    if (out_token.size() < MIN_TOKEN_LEN) {
        if (!out_token.empty()) {
            Sha256::secure_zero(&out_token[0], out_token.size());
            out_token.clear();
        }
        out_err = "RPC auth token must be at least " + std::to_string(MIN_TOKEN_LEN) +
                  " characters (use './modchip cluster keygen')";
        return false;
    }
    return true;
}

inline bool load_configured_token(const std::string & explicit_file, std::string & out_token, std::string & out_err) {
    out_token.clear();
    out_err.clear();

    if (!explicit_file.empty()) {
        return read_token_file(explicit_file, out_token, out_err);
    }
    const char * env_file = std::getenv("MODCHIP_RPC_TOKEN_FILE");
    if (env_file && env_file[0]) {
        return read_token_file(env_file, out_token, out_err);
    }
    const char * env_tok = std::getenv("MODCHIP_RPC_TOKEN");
    if (env_tok && env_tok[0]) {
        out_token = trim_token(env_tok);
        if (out_token.size() < MIN_TOKEN_LEN) {
            if (!out_token.empty()) {
                Sha256::secure_zero(&out_token[0], out_token.size());
                out_token.clear();
            }
            out_err = "MODCHIP_RPC_TOKEN must be at least " + std::to_string(MIN_TOKEN_LEN) +
                      " characters (use './modchip cluster keygen')";
            return false;
        }
        return true;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Mutual Challenge-Response Protocol (MODCHIP_RPC_AUTH_V1)
// Domain-separated per channel ("rpc" vs "comm") with monotonic total deadline.
// ---------------------------------------------------------------------------
inline bool compute_auth_tag(const std::string & token,
                             const char * channel,
                             const char * direction,
                             const uint8_t nonce_a[NONCE_SIZE],
                             const uint8_t nonce_b[NONCE_SIZE],
                             uint8_t out_tag[TAG_SIZE]) {
    if (!channel || !direction) {
        return false;
    }
    std::string label = std::string("modchip-rpc-v1:") + channel + ":" + direction + ":";
    std::array<uint8_t, 128> msg{};
    const size_t total = label.size() + NONCE_SIZE + NONCE_SIZE;
    if (total > msg.size()) {
        return false;
    }
    std::memcpy(msg.data(), label.data(), label.size());
    std::memcpy(msg.data() + label.size(), nonce_a, NONCE_SIZE);
    std::memcpy(msg.data() + label.size() + NONCE_SIZE, nonce_b, NONCE_SIZE);
    hmac_sha256(reinterpret_cast<const uint8_t *>(token.data()), token.size(),
                msg.data(), total, out_tag);
    Sha256::secure_zero(msg.data(), msg.size());
    return true;
}

inline int remaining_ms_until(std::chrono::steady_clock::time_point deadline) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
        return 0;
    }
    const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return rem > 0 ? static_cast<int>(rem) : 1;
}

template <typename SockPtr>
inline bool server_handshake(const SockPtr & sock, const std::string & token,
                             const char * channel, std::string & out_err,
                             int total_timeout_ms = HANDSHAKE_TIMEOUT_MS) {
    out_err.clear();
    if (token.empty()) {
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(total_timeout_ms);

    uint8_t challenge[5 + NONCE_SIZE];
    std::memcpy(challenge, AUTH_MAGIC, 4);
    challenge[4] = PROTO_VERSION;
    uint8_t * server_nonce = challenge + 5;
    if (!fill_random_bytes(server_nonce, NONCE_SIZE)) {
        out_err = "CSPRNG failure generating server nonce";
        return false;
    }
    int rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->send_data_deadline(challenge, sizeof(challenge), rem) || !sock->flush()) {
        out_err = "failed to send auth challenge (timeout or peer closed)";
        return false;
    }

    uint8_t resp[NONCE_SIZE + TAG_SIZE];
    rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->recv_data_deadline(resp, sizeof(resp), rem)) {
        out_err = "failed to receive client auth response (unauthenticated client or handshake deadline exceeded)";
        return false;
    }
    const uint8_t * client_nonce = resp;
    const uint8_t * client_tag   = resp + NONCE_SIZE;

    uint8_t expected_c2s[TAG_SIZE];
    if (!compute_auth_tag(token, channel, "c2s", server_nonce, client_nonce, expected_c2s)) {
        out_err = "internal auth domain label overflow";
        return false;
    }
    const bool ok = ct_memeq(client_tag, expected_c2s, TAG_SIZE);
    Sha256::secure_zero(expected_c2s, sizeof(expected_c2s));
    if (!ok) {
        out_err = "client HMAC-SHA256 authentication tag mismatch";
        return false;
    }

    uint8_t server_tag[TAG_SIZE];
    if (!compute_auth_tag(token, channel, "s2c", client_nonce, server_nonce, server_tag)) {
        out_err = "internal auth domain label overflow";
        return false;
    }
    rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->send_data_deadline(server_tag, sizeof(server_tag), rem) || !sock->flush()) {
        out_err = "failed to send server auth confirmation";
        return false;
    }
    return true;
}

template <typename SockPtr>
inline bool client_handshake(const SockPtr & sock, const std::string & token,
                             const char * channel, std::string & out_err,
                             int total_timeout_ms = HANDSHAKE_TIMEOUT_MS) {
    out_err.clear();
    if (token.empty()) {
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(total_timeout_ms);

    uint8_t challenge[5 + NONCE_SIZE];
    int rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->recv_data_deadline(challenge, sizeof(challenge), rem)) {
        out_err = "failed to receive server auth challenge (is worker running with auth token?)";
        return false;
    }
    if (std::memcmp(challenge, AUTH_MAGIC, 4) != 0 || challenge[4] != PROTO_VERSION) {
        out_err = "unexpected RPC auth banner from server (check protocol version and auth token)";
        return false;
    }
    const uint8_t * server_nonce = challenge + 5;

    uint8_t resp[NONCE_SIZE + TAG_SIZE];
    uint8_t * client_nonce = resp;
    uint8_t * client_tag   = resp + NONCE_SIZE;
    if (!fill_random_bytes(client_nonce, NONCE_SIZE)) {
        out_err = "CSPRNG failure generating client nonce";
        return false;
    }
    if (!compute_auth_tag(token, channel, "c2s", server_nonce, client_nonce, client_tag)) {
        out_err = "internal auth domain label overflow";
        return false;
    }
    rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->send_data_deadline(resp, sizeof(resp), rem) || !sock->flush()) {
        out_err = "failed to send client auth response";
        return false;
    }

    uint8_t server_tag[TAG_SIZE];
    rem = remaining_ms_until(deadline);
    if (rem <= 0 || !sock->recv_data_deadline(server_tag, sizeof(server_tag), rem)) {
        out_err = "server rejected authentication token (connection closed or timeout)";
        return false;
    }
    uint8_t expected_s2c[TAG_SIZE];
    if (!compute_auth_tag(token, channel, "s2c", client_nonce, server_nonce, expected_s2c)) {
        out_err = "internal auth domain label overflow";
        return false;
    }
    const bool ok = ct_memeq(server_tag, expected_s2c, TAG_SIZE);
    Sha256::secure_zero(expected_s2c, sizeof(expected_s2c));
    if (!ok) {
        out_err = "server HMAC-SHA256 authentication tag mismatch (possible MITM or token mismatch)";
        return false;
    }
    return true;
}

} // namespace modchip_rpc_auth
