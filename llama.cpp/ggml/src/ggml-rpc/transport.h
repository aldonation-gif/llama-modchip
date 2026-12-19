#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

struct socket_t;
typedef std::shared_ptr<socket_t> socket_ptr;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB
static constexpr size_t RPC_CONN_CAPS_SIZE = 24;

struct socket_t {
    ~socket_t();

    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    // Bounded-deadline send/recv for authentication handshakes (total timeout across all partial I/O).
    bool send_data_deadline(const void * data, size_t size, int total_timeout_ms);
    bool recv_data_deadline(void * data, size_t size, int total_timeout_ms);
    // Full-duplex deadlock-free pairwise TCP exchange (poll-driven interleaved send/recv; ordered on RDMA).
    bool exchange_full_duplex(const void * send_buf, void * recv_buf, size_t size, uint32_t rank);
    // Must be called at every message boundary: the RDMA transport coalesces
    // writes into fixed-size frames and posts the trailing partial frame only
    // here. No-op on TCP.
    bool flush();
    bool set_io_timeout(int timeout_ms);

    socket_ptr accept();
    socket_ptr accept_timeout(int timeout_ms);

    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);
    const char * transport_name() const;

    static socket_ptr create_server(const char * host, int port);
    static socket_ptr connect(const char * host, int port);

private:
    struct impl;
    explicit socket_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

bool rpc_transport_init();
void rpc_transport_shutdown();
