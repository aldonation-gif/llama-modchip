#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "../../ggml/src/ggml-rpc/rpc-auth.h"
#ifdef _WIN32
#  define NOMINMAX
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#else
#  include <csignal>
#  include <unistd.h>
#endif
#include <algorithm>
#include <clocale>
#include <filesystem>
#include <regex>
#include <stdio.h>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif


// NOTE: this is copied from common.cpp to avoid linking with libcommon
static std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

// NOTE: this is copied from common.cpp to avoid linking with libcommon
#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

// NOTE: this is copied from common.cpp to avoid linking with libcommon
static std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

// NOTE: this is copied from common.h to avoid linking with libcommon
static bool common_create_directories(const std::filesystem::path & path, std::error_code & ec) {
#if defined(__linux__)
    return std::filesystem::create_directories(path / "", ec);
#else
    return std::filesystem::create_directories(path, ec);
#endif
}

struct rpc_server_params {
    std::string              host            = "127.0.0.1";
    int                      port            = 50052;
    bool                     use_cache       = false;
    int                      n_threads       = std::max(1U, std::thread::hardware_concurrency()/2);
    std::vector<std::string> devices;
    std::string              auth_token_file;
};

static void print_usage(int /*argc*/, char ** argv, rpc_server_params params) {
    fprintf(stderr, "Usage: %s [options]\n\n", argv[0]);
    fprintf(stderr, "options:\n");
    fprintf(stderr, "  -h, --help                       show this help message and exit\n");
    fprintf(stderr, "  -t, --threads N                  number of threads for the CPU device (default: %d)\n", params.n_threads);
    fprintf(stderr, "  -d, --device <dev1,dev2,...>     comma-separated list of devices\n");
    fprintf(stderr, "  -H, --host HOST                  host to bind to (default: %s)\n", params.host.c_str());
    fprintf(stderr, "  -p, --port PORT                  port to bind to (default: %d)\n", params.port);
    fprintf(stderr, "  -c, --cache                      enable local file cache\n");
    fprintf(stderr, "  --auth-token-file PATH           0600 file containing >=32-char HMAC-SHA256 PSK (or set MODCHIP_RPC_TOKEN / MODCHIP_RPC_TOKEN_FILE)\n");
    fprintf(stderr, "\n");
}

static bool rpc_server_params_parse(int argc, char ** argv, rpc_server_params & params) {
    std::string arg;
    for (int i = 1; i < argc; i++) {
        arg = argv[i];
        if (arg == "-H" || arg == "--host") {
            if (++i >= argc) {
                return false;
            }
            params.host = argv[i];
        } else if (arg == "-t" || arg == "--threads") {
            if (++i >= argc) {
                return false;
            }
            params.n_threads = std::stoi(argv[i]);
            if (params.n_threads <= 0) {
                fprintf(stderr, "error: invalid number of threads: %d\n", params.n_threads);
                return false;
            }
        } else if (arg == "-d" || arg == "--device") {
            if (++i >= argc) {
                return false;
            }
            const std::regex regex{ R"([,/]+)" };
            std::string dev_str = argv[i];
            std::sregex_token_iterator iter(dev_str.begin(), dev_str.end(), regex, -1);
            std::sregex_token_iterator end;
            for ( ; iter != end; ++iter) {
                try {
                    params.devices.push_back(*iter);
                } catch (const std::exception & ) {
                    fprintf(stderr, "error: invalid device: %s\n", iter->str().c_str());
                    return false;
                }
            }
        } else if (arg == "-p" || arg == "--port") {
            if (++i >= argc) {
                return false;
            }
            params.port = std::stoi(argv[i]);
            if (params.port <= 0 || params.port > 65535) {
                return false;
            }
        } else if (arg == "-c" || arg == "--cache") {
            params.use_cache = true;
        } else if (arg == "--auth-token-file") {
            if (++i >= argc) {
                return false;
            }
            params.auth_token_file = argv[i];
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argc, argv, params);
            exit(0);
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            print_usage(argc, argv, params);
            exit(0);
        }
    }
    return true;
}

static std::vector<ggml_backend_dev_t> get_devices(const rpc_server_params & params) {
    std::vector<ggml_backend_dev_t> devices;
    if (!params.devices.empty()) {
        for (auto device : params.devices) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(device.c_str());
            if (dev) {
                devices.push_back(dev);
            } else {
                fprintf(stderr, "error: unknown device: %s\n", device.c_str());
                fprintf(stderr, "available devices:\n");
                for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                    auto * dev = ggml_backend_dev_get(i);
                    size_t free, total;
                    ggml_backend_dev_memory(dev, &free, &total);
                    printf("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
                }
                return {};
            }
        }
    }

    // Try non-CPU devices first
    if (devices.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(dev);
            if (dev_type != GGML_BACKEND_DEVICE_TYPE_CPU && dev_type != GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                devices.push_back(dev);
            }
        }
    }

    // If there are no accelerators, fallback to CPU device
    if (devices.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (dev) {
            devices.push_back(dev);
        }
    }

    return devices;
}

int main(int argc, char * argv[]) {
    std::setlocale(LC_NUMERIC, "C");
#ifndef _WIN32
    // Prevent abrupt peer disconnects from terminating the RPC server daemon via SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif

    ggml_backend_load_all();

    rpc_server_params params;
    if (!rpc_server_params_parse(argc, argv, params)) {
        fprintf(stderr, "Invalid parameters\n");
        return 1;
    }

    modchip_rpc_auth::ScopedSecret auth_token;
    std::string auth_err;
    if (!modchip_rpc_auth::load_configured_token(params.auth_token_file, auth_token.value, auth_err)) {
        fprintf(stderr, "error: %s\n", auth_err.c_str());
        return 1;
    }
    if (!params.auth_token_file.empty()) {
#ifdef _WIN32
        _putenv_s("MODCHIP_RPC_TOKEN_FILE", params.auth_token_file.c_str());
#else
        setenv("MODCHIP_RPC_TOKEN_FILE", params.auth_token_file.c_str(), 1);
#endif
    }

    const bool is_loopback = modchip_rpc_auth::is_loopback_host(params.host);
    if (!is_loopback && auth_token.empty()) {
        fprintf(stderr, "\n");
        fprintf(stderr, "ERROR: Refusing to bind ggml-rpc-server to non-loopback host '%s' without authentication!\n", params.host.c_str());
        fprintf(stderr, "       Unauthenticated RPC allows arbitrary tensor allocation and execution on this host.\n");
        fprintf(stderr, "       Either:\n");
        fprintf(stderr, "         1. Bind to 127.0.0.1 (default) and connect via SSH tunnel ('./modchip cluster start --ssh-workers ...'), OR\n");
        fprintf(stderr, "         2. Generate a 256-bit PSK ('./modchip cluster keygen') and pass --auth-token-file <path> (chmod 0600)\n");
        fprintf(stderr, "            or set MODCHIP_RPC_TOKEN / MODCHIP_RPC_TOKEN_FILE.\n");
        fprintf(stderr, "\n");
        return 1;
    }
    if (!is_loopback) {
        fprintf(stderr, "[modchip-rpc] Non-loopback bind '%s' protected by HMAC-SHA256 mutual challenge-response admission auth.\n", params.host.c_str());
        fprintf(stderr, "[modchip-rpc] Note: Post-handshake TCP RPC frames are plaintext (trusted switched LAN only);\n");
        fprintf(stderr, "[modchip-rpc]       use SSH tunneling (--ssh-workers) or WireGuard/Tailscale for transport encryption.\n");
    }
    auth_token.wipe();

    auto devices = get_devices(params);
    if (devices.empty()) {
        fprintf(stderr, "No devices found\n");
        return 1;
    }
    std::string endpoint = (params.host.find(':') != std::string::npos && params.host.front() != '[')
        ? ("[" + params.host + "]:" + std::to_string(params.port))
        : (params.host + ":" + std::to_string(params.port));
    const char * cache_dir = nullptr;
    std::string cache_dir_str;
    if (params.use_cache) {
        const std::filesystem::path cache_dir_path = fs_get_cache_directory() / "rpc";
        std::error_code ec;
        common_create_directories(cache_dir_path, ec);
        if (ec) {
            fprintf(stderr, "Failed to create cache directory: %s\n", cache_dir_path.string().c_str());
            return 1;
        }
        cache_dir_str = cache_dir_path.string();
        cache_dir = cache_dir_str.c_str();
    }

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (!reg) {
        fprintf(stderr, "Failed to find RPC backend\n");
        return 1;
    }

    auto start_server_fn = (decltype(ggml_backend_rpc_start_server)*) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    if (!start_server_fn) {
        fprintf(stderr, "Failed to obtain RPC backend start server function\n");
        return 1;
    }

    start_server_fn(endpoint.c_str(), cache_dir, params.n_threads, devices.size(), devices.data());
    return 0;
}
