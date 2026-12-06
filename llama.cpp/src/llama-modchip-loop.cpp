#include "llama-modchip-loop.h"

#include "llama-hparams.h"
#include "llama-impl.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

// ============================================================================
// Hardened self-contained JSON + safetensors reader (libllama has no JSON dep)
// ============================================================================
namespace {

static constexpr int MAX_JSON_DEPTH = 32;

struct jval {
    enum kind_t { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } kind = J_NULL;
    bool   b = false;
    double d = 0.0;
    std::string s;
    std::vector<jval> arr;
    std::map<std::string, jval> obj;

    bool has(const std::string & k) const { return kind == J_OBJ && obj.find(k) != obj.end(); }
    const jval & at(const std::string & k) const { return obj.at(k); }

    int as_int(int def = 0) const { return kind == J_NUM ? (int) std::llround(d) : def; }
    int64_t as_i64(int64_t def = 0) const { return kind == J_NUM ? (int64_t) std::llround(d) : def; }
    double as_double(double def = 0.0) const { return kind == J_NUM ? d : def; }
    bool as_bool(bool def = false) const { return kind == J_BOOL ? b : def; }
    std::string as_str(const std::string & def = "") const { return kind == J_STR ? s : def; }
};

struct jparser {
    const char * p;
    const char * end;

    void skip_ws() {
        while (p < end && std::isspace((unsigned char) *p)) {
            ++p;
        }
    }

    char peek() {
        skip_ws();
        return p < end ? *p : '\0';
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    static void append_utf8(std::string & out, unsigned cp) {
        if (cp < 0x80u) {
            out.push_back((char) cp);
        } else if (cp < 0x800u) {
            out.push_back((char) (0xC0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char) (0xE0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        if (!consume('"')) {
            throw std::runtime_error("JSON: expected '\"'");
        }
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) {
                    throw std::runtime_error("JSON: unterminated escape");
                }
                char e = *p++;
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 > end) {
                            throw std::runtime_error("JSON: short \\u escape");
                        }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = p[i];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                            else throw std::runtime_error("JSON: invalid hex digit in \\u escape");
                        }
                        p += 4;
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON: invalid escape character");
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') {
            throw std::runtime_error("JSON: unterminated string");
        }
        ++p;
        return out;
    }

    jval parse_val(int depth = 0) {
        if (depth > MAX_JSON_DEPTH) {
            throw std::runtime_error("JSON: maximum nesting depth exceeded");
        }
        char c = peek();
        if (c == '"') {
            jval v;
            v.kind = jval::J_STR;
            v.s = parse_string();
            return v;
        }
        if (c == '{') {
            ++p;
            jval v;
            v.kind = jval::J_OBJ;
            if (consume('}')) {
                return v;
            }
            while (true) {
                std::string k = parse_string();
                if (!consume(':')) {
                    throw std::runtime_error("JSON: expected ':'");
                }
                v.obj.emplace(std::move(k), parse_val(depth + 1));
                if (consume('}')) {
                    break;
                }
                if (!consume(',')) {
                    throw std::runtime_error("JSON: expected ',' or '}'");
                }
            }
            return v;
        }
        if (c == '[') {
            ++p;
            jval v;
            v.kind = jval::J_ARR;
            if (consume(']')) {
                return v;
            }
            while (true) {
                v.arr.push_back(parse_val(depth + 1));
                if (consume(']')) {
                    break;
                }
                if (!consume(',')) {
                    throw std::runtime_error("JSON: expected ',' or ']'");
                }
            }
            return v;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            jval v;
            v.kind = jval::J_BOOL;
            v.b = true;
            return v;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            jval v;
            v.kind = jval::J_BOOL;
            v.b = false;
            return v;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            jval v;
            v.kind = jval::J_NULL;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char * next = nullptr;
            double num = std::strtod(p, &next);
            if (next == p || next > end || !std::isfinite(num)) {
                throw std::runtime_error("JSON: invalid number");
            }
            p = next;
            jval v;
            v.kind = jval::J_NUM;
            v.d = num;
            return v;
        }
        throw std::runtime_error(format("JSON: unexpected char '%c'", c));
    }
};

jval parse_json(const std::string & text) {
    jparser jp { text.data(), text.data() + text.size() };
    jval v = jp.parse_val(0);
    jp.skip_ws();
    if (jp.p != jp.end) {
        throw std::runtime_error("JSON: trailing garbage after root value");
    }
    return v;
}

int parse_strict_int(const char * s, const char * name) {
    errno = 0;
    char * endp = nullptr;
    long v = std::strtol(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0' || v < INT_MIN || v > INT_MAX) {
        throw std::runtime_error(format("Invalid integer for %s: '%s'", name, s));
    }
    return (int) v;
}

float parse_strict_float(const char * s, const char * name) {
    errno = 0;
    char * endp = nullptr;
    float v = std::strtof(s, &endp);
    if (errno != 0 || endp == s || *endp != '\0' || !std::isfinite(v)) {
        throw std::runtime_error(format("Invalid float for %s: '%s'", name, s));
    }
    return v;
}

bool file_exists(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    return f.good();
}

std::string read_text_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open file: " + p);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct st_tensor_info {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t n_elements = 0;
    uint64_t off_begin  = 0;
    uint64_t off_end    = 0;
};

struct safetensors_file {
    std::string path;
    uint64_t file_size = 0;
    uint64_t data_base = 0;
    std::map<std::string, st_tensor_info> tensors;

    void open(const std::string & p) {
        path = p;
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("Failed to open safetensors file: " + p);
        }
        const std::streamoff fsz = f.tellg();
        if (fsz < 8) {
            throw std::runtime_error("Truncated safetensors file: " + p);
        }
        file_size = (uint64_t) fsz;
        f.seekg(0, std::ios::beg);

        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char *>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ULL << 20) || hdr_len > file_size - 8ULL) {
            throw std::runtime_error("Invalid safetensors header length in " + p);
        }
        std::string hdr_str((size_t) hdr_len, '\0');
        f.read(&hdr_str[0], (std::streamsize) hdr_len);
        if (!f) {
            throw std::runtime_error("Truncated safetensors header in " + p);
        }
        data_base = 8ULL + hdr_len;
        const uint64_t data_len = file_size - data_base;

        jval root = parse_json(hdr_str);
        if (root.kind != jval::J_OBJ) {
            throw std::runtime_error("Invalid safetensors JSON header");
        }
        for (const auto & kv : root.obj) {
            if (kv.first == "__metadata__") {
                continue;
            }
            const jval & tv = kv.second;
            if (!tv.has("dtype") || !tv.has("shape") || !tv.has("data_offsets")) {
                throw std::runtime_error("Malformed safetensors entry: " + kv.first);
            }
            st_tensor_info info;
            info.dtype = tv.at("dtype").as_str();
            uint64_t numel = 1;
            for (const auto & sv : tv.at("shape").arr) {
                const int64_t dim = sv.as_i64(-1);
                if (dim <= 0) {
                    throw std::runtime_error("Non-positive tensor dimension in safetensors: " + kv.first);
                }
                if (numel > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) dim) {
                    throw std::runtime_error("Tensor element count overflow in safetensors: " + kv.first);
                }
                numel *= (uint64_t) dim;
                info.shape.push_back(dim);
            }
            info.n_elements = numel;

            const auto & offs = tv.at("data_offsets").arr;
            if (offs.size() != 2) {
                throw std::runtime_error("Invalid data_offsets for tensor: " + kv.first);
            }
            const int64_t ob = offs[0].as_i64(-1);
            const int64_t oe = offs[1].as_i64(-1);
            if (ob < 0 || oe < ob || (uint64_t) oe > data_len) {
                throw std::runtime_error("Out-of-bounds data_offsets for tensor: " + kv.first);
            }
            info.off_begin = (uint64_t) ob;
            info.off_end   = (uint64_t) oe;
            tensors.emplace(kv.first, std::move(info));
        }
    }

    bool has(const std::string & name) const {
        return tensors.find(name) != tensors.end();
    }

    std::vector<float> read_f32(std::ifstream & f, const std::string & name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Missing tensor in loop adapter safetensors: " + name);
        }
        const auto & info = it->second;
        const uint64_t n      = info.n_elements;
        const uint64_t nbytes = info.off_end - info.off_begin;

        uint64_t elem_sz = 0;
        if (info.dtype == "F32")       elem_sz = 4;
        else if (info.dtype == "BF16") elem_sz = 2;
        else if (info.dtype == "F16")  elem_sz = 2;
        else throw std::runtime_error("Unsupported dtype '" + info.dtype + "' for loop adapter tensor: " + name);

        if (n > std::numeric_limits<uint64_t>::max() / elem_sz || nbytes != n * elem_sz) {
            throw std::runtime_error(format("%s byte-size mismatch for tensor: %s", info.dtype.c_str(), name.c_str()));
        }

        std::vector<uint8_t> raw((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + info.off_begin), std::ios::beg);
        f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) nbytes);
        if (!f) {
            throw std::runtime_error("Failed reading tensor bytes: " + name);
        }

        std::vector<float> out((size_t) n);
        if (info.dtype == "F32") {
            std::memcpy(out.data(), raw.data(), (size_t) nbytes);
        } else if (info.dtype == "BF16") {
            const uint16_t * src = reinterpret_cast<const uint16_t *>(raw.data());
            for (uint64_t i = 0; i < n; ++i) {
                uint32_t u = (uint32_t) src[i] << 16;
                std::memcpy(&out[(size_t) i], &u, 4);
            }
        } else {
            const ggml_fp16_t * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
            for (uint64_t i = 0; i < n; ++i) {
                out[(size_t) i] = ggml_fp16_to_fp32(src[i]);
            }
        }
        return out;
    }
};

// Transpose row-major [R, C] into row-major [C, R] (which in GGML is ne[0]=R, ne[1]=C)
// and upload via ggml_backend_tensor_set so it works on CPU, CUDA, Metal, and Vulkan.
void upload_transposed_2d(ggml_tensor * dst, const std::vector<float> & src, int64_t R, int64_t C) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->ne[0] == R && dst->ne[1] == C);
    GGML_ASSERT((int64_t) src.size() == R * C);
    std::vector<float> tmp((size_t) (R * C));
    for (int64_t r = 0; r < R; ++r) {
        const float * srow = src.data() + r * C;
        for (int64_t c = 0; c < C; ++c) {
            tmp[(size_t) (c * R + r)] = srow[c];
        }
    }
    ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(float));
}

void upload_f32_transform(ggml_tensor * dst, const std::vector<float> & src, float (*fn)(float)) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT((int64_t) src.size() == ggml_nelements(dst));
    if (!fn) {
        ggml_backend_tensor_set(dst, src.data(), 0, src.size() * sizeof(float));
    } else {
        std::vector<float> tmp(src.size());
        for (size_t i = 0; i < src.size(); ++i) {
            tmp[i] = fn(src[i]);
        }
        ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size() * sizeof(float));
    }
}

float fn_one_plus(float v) { return 1.0f + v; }
float fn_tanh(float v) { return std::tanh(v); }
float fn_one_plus_tanh_dk(float v) { return 1.0f + std::tanh(v - 1.0f); }

} // namespace

// ============================================================================
// llama_modchip_loop_adapter
// ============================================================================

llama_modchip_loop_adapter::~llama_modchip_loop_adapter() {
    if (buf_weights) {
        ggml_backend_buffer_free(buf_weights);
        buf_weights = nullptr;
    }
    if (ctx_weights) {
        ggml_free(ctx_weights);
        ctx_weights = nullptr;
    }
}

bool llama_modchip_loop_adapter::has_mixer(int il) const {
    return std::find(mixer_layers.begin(), mixer_layers.end(), il) != mixer_layers.end();
}

int llama_modchip_loop_adapter::pass_slot(int pass_idx) const {
    // pass_idx is 1-based extra pass (1 .. num_passes-1); slot is 0-based into passes[]
    const int slot = pass_idx - 1;
    GGML_ASSERT(slot >= 0 && slot < (int) passes.size());
    return slot;
}

bool llama_modchip_loop_adapter::load(
        const std::string & path,
        const llama_hparams & hparams,
        bool no_alloc,
        const std::function<ggml_backend_buffer_type_t(int)> & select_buft_fn) {
    // Resolve .safetensors and companion .json paths
    std::string st_path;
    std::string json_path;

    auto ends_with = [](const std::string & s, const std::string & suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };

    if (ends_with(path, ".safetensors")) {
        st_path = path;
        json_path = path.substr(0, path.size() - std::strlen(".safetensors")) + ".json";
    } else {
        std::string dir = path;
        while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) {
            dir.pop_back();
        }
        st_path   = dir + "/loop_adapter_mlx.safetensors";
        json_path = dir + "/loop_adapter_mlx.json";
    }

    if (!file_exists(st_path)) {
        throw std::runtime_error("Loop adapter safetensors not found: " + st_path);
    }
    if (!file_exists(json_path)) {
        throw std::runtime_error("Loop adapter manifest JSON not found: " + json_path);
    }

    source_path = st_path;

    // 1. Parse JSON manifest with strict schema validation
    jval meta = parse_json(read_text_file(json_path));
    if (meta.kind != jval::J_OBJ) {
        throw std::runtime_error("Invalid loop adapter JSON manifest: " + json_path);
    }

    const std::string fmt = meta.has("format") ? meta.at("format").as_str() : "";
    if (!fmt.empty() && fmt != "mlx_serve_looped_qwen4_exp_v1") {
        throw std::runtime_error(format("Unsupported loop adapter format '%s' (expected 'mlx_serve_looped_qwen4_exp_v1')",
                fmt.c_str()));
    }

    bundle_num_passes = meta.has("num_passes")  ? meta.at("num_passes").as_int(3)  : 3;
    num_passes        = bundle_num_passes;
    core_start        = meta.has("core_start")  ? meta.at("core_start").as_int(12) : 12;
    core_end          = meta.has("core_end")    ? meta.at("core_end").as_int(28)   : 28;
    hc_count          = meta.has("hc_count")    ? meta.at("hc_count").as_int(4)    : 4;
    hidden_size       = meta.has("hidden_size") ? meta.at("hidden_size").as_int(2048) : 2048;

    mixer_layers.clear();
    if (meta.has("mixer_layers") && meta.at("mixer_layers").kind == jval::J_ARR) {
        for (const auto & v : meta.at("mixer_layers").arr) {
            mixer_layers.push_back(v.as_int());
        }
    }

    const std::string msrc = meta.has("mixer_source") ? meta.at("mixer_source").as_str("core_exit") : "core_exit";
    if (msrc != "core_exit" && msrc != "layer_tap") {
        throw std::runtime_error("Unsupported loop adapter mixer_source: " + msrc);
    }
    mixer_source_core_exit = (msrc == "core_exit");

    const std::string shat = meta.has("s_hat_mode") ? meta.at("s_hat_mode").as_str("rms_match") : "rms_match";
    if (shat != "rms_match" && shat != "mul_ref_rms") {
        throw std::runtime_error("Unsupported loop adapter s_hat_mode: " + shat);
    }
    s_hat_rms_match = (shat == "rms_match");

    delta_rms_match = meta.has("delta_rms_match") ? meta.at("delta_rms_match").as_bool(false) : false;
    sushi_compat    = meta.has("sushi_compat")    ? meta.at("sushi_compat").as_bool(false)    : false;

    loop_cd_omega = (float) (meta.has("loop_cd_omega") ? meta.at("loop_cd_omega").as_double(0.0) : 0.0);

    const std::string cd_ref = meta.has("loop_cd_ref") ? meta.at("loop_cd_ref").as_str("first") : "first";
    if (cd_ref != "first" && cd_ref != "prev") {
        throw std::runtime_error("Unsupported loop_cd_ref: " + cd_ref);
    }
    loop_cd_ref_first = (cd_ref == "first");

    const std::string cd_rms = meta.has("loop_cd_rms_mode") ? meta.at("loop_cd_rms_mode").as_str("per_stream") : "per_stream";
    if (cd_rms != "per_stream" && cd_rms != "global") {
        throw std::runtime_error("Unsupported loop_cd_rms_mode: " + cd_rms);
    }
    loop_cd_rms_per_stream = (cd_rms == "per_stream");
    loop_cd_rms_match      = meta.has("loop_cd_rms_match") ? meta.at("loop_cd_rms_match").as_bool(true) : true;

    // Strict CLI / env overrides
    if (const char * env_t = std::getenv("LLAMA_MODCHIP_LOOP_PASSES")) {
        if (env_t[0] != '\0') {
            int t_ovr = parse_strict_int(env_t, "LLAMA_MODCHIP_LOOP_PASSES");
            if (t_ovr < 1) {
                throw std::runtime_error(format("LLAMA_MODCHIP_LOOP_PASSES must be >= 1, got %d", t_ovr));
            }
            num_passes = t_ovr;
        }
    }
    bool user_cd_omega_set = false;
    if (const char * env_cd = std::getenv("LLAMA_MODCHIP_LOOP_CD_OMEGA")) {
        if (env_cd[0] != '\0') {
            loop_cd_omega = parse_strict_float(env_cd, "LLAMA_MODCHIP_LOOP_CD_OMEGA");
            user_cd_omega_set = true;
        }
    }
    if (const char * env_ref = std::getenv("LLAMA_MODCHIP_LOOP_CD_REF")) {
        if (env_ref[0] != '\0') {
            if (std::strcmp(env_ref, "first") != 0 && std::strcmp(env_ref, "prev") != 0) {
                throw std::runtime_error(format("LLAMA_MODCHIP_LOOP_CD_REF must be 'first' or 'prev', got '%s'", env_ref));
            }
            loop_cd_ref_first = (std::strcmp(env_ref, "first") == 0);
        }
    }
    loop_pullback_active = false;
    loop_pullback_coeffs.clear();
    pullback_c = nullptr;
    if (const char * env_pb = std::getenv("LLAMA_MODCHIP_LOOP_PULLBACK")) {
        std::string pb_spec(env_pb);
        while (!pb_spec.empty() && (pb_spec.front() == ' ' || pb_spec.front() == '\t')) pb_spec.erase(pb_spec.begin());
        while (!pb_spec.empty() && (pb_spec.back()  == ' ' || pb_spec.back()  == '\t')) pb_spec.pop_back();
        if (!pb_spec.empty() && pb_spec != "off" && pb_spec != "none") {
            if (pb_spec == "b2plus" || pb_spec == "B2+") {
                if (hc_count != 4) {
                    throw std::runtime_error(format("LLAMA_MODCHIP_LOOP_PULLBACK=b2plus requires hc_count=4, got %d", hc_count));
                }
                // HanaLLM B2+ calibrated T=2 per-stream pullback coefficients (MIT, looped-qwen4-b2plus-notes)
                loop_pullback_coeffs = { -0.380894f, -0.435584f, -0.400372f, -0.216942f };
            } else {
                size_t start = 0;
                while (start <= pb_spec.size()) {
                    const size_t comma = pb_spec.find(',', start);
                    std::string tok = (comma == std::string::npos)
                        ? pb_spec.substr(start)
                        : pb_spec.substr(start, comma - start);
                    while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
                    while (!tok.empty() && (tok.back()  == ' ' || tok.back()  == '\t')) tok.pop_back();
                    if (tok.empty()) {
                        throw std::runtime_error(format("Empty entry in LLAMA_MODCHIP_LOOP_PULLBACK='%s'", pb_spec.c_str()));
                    }
                    const float v = parse_strict_float(tok.c_str(), "LLAMA_MODCHIP_LOOP_PULLBACK");
                    if (std::fabs(v) > 10.0f) {
                        throw std::runtime_error(format("LLAMA_MODCHIP_LOOP_PULLBACK coefficient %.4f exceeds sanity bound [-10, 10]", v));
                    }
                    loop_pullback_coeffs.push_back(v);
                    if (comma == std::string::npos) {
                        break;
                    }
                    start = comma + 1;
                }
                if ((int) loop_pullback_coeffs.size() != hc_count) {
                    throw std::runtime_error(format(
                            "LLAMA_MODCHIP_LOOP_PULLBACK expected %d comma-separated floats (one per HC stream), got %zu",
                            hc_count, loop_pullback_coeffs.size()));
                }
            }
            if (loop_cd_omega != 0.0f) {
                if (user_cd_omega_set) {
                    throw std::runtime_error("Cannot combine --loop-pullback with explicit non-zero --loop-cd-omega");
                }
                LLAMA_LOG_INFO("%s: --loop-pullback overrides manifest default loop_cd_omega=%.3f -> 0.0\n",
                        __func__, loop_cd_omega);
                loop_cd_omega = 0.0f;
            }
            loop_pullback_active = true;
        }
    }

    // Validate compatibility against the loaded Qwen4 GGUF
    if (hc_count != (int) hparams.dsv4_hc_mult) {
        throw std::runtime_error(format("Loop adapter hc_count (%d) != model hc_count (%u)",
                hc_count, hparams.dsv4_hc_mult));
    }
    if (hidden_size != (int) hparams.n_embd) {
        throw std::runtime_error(format("Loop adapter hidden_size (%d) != model n_embd (%u)",
                hidden_size, hparams.n_embd));
    }
    if (core_start <= 0 || core_start >= core_end || core_end > (int) hparams.n_layer()) {
        throw std::runtime_error(format("Loop adapter core [%d, %d) out of range for model n_layer=%u",
                core_start, core_end, hparams.n_layer()));
    }
    for (int il = core_start; il < core_end; ++il) {
        if (hparams.is_ple(il)) {
            throw std::runtime_error(format("Loop adapter core [%d, %d) overlaps PLE layer %d (PLE must reside in Prelude)",
                    core_start, core_end, il));
        }
    }
    for (int lid : mixer_layers) {
        if (lid < core_start || lid >= core_end) {
            throw std::runtime_error(format("Loop adapter mixer layer %d outside core [%d, %d)",
                    lid, core_start, core_end));
        }
    }

    // 2. Inspect safetensors header
    safetensors_file sf;
    sf.open(st_path);

    int n_lora_tensors = 0;
    for (const auto & kv : sf.tensors) {
        if (kv.first.find(".layers.") != std::string::npos) {
            ++n_lora_tensors;
        }
    }
    if (n_lora_tensors > 0) {
        throw std::runtime_error(format(
                "Loop adapter contains %d non-zero layer LoRA tensors; v3.4.0 supports pure-recurrence bundles (--strip-zero-loras) only",
                n_lora_tensors));
    }

    // Infer entry_rank and mixer_rank directly from tensor shapes
    const int64_t hc_dim = (int64_t) hc_count * hidden_size;
    if (!sf.has("workspace_entry.entry_a_t") || !sf.has("workspace_entry.entry_b_t")) {
        throw std::runtime_error("Loop adapter missing workspace_entry.entry_{a,b}_t");
    }
    const auto & ea_shape = sf.tensors.at("workspace_entry.entry_a_t").shape;
    if (ea_shape.size() != 2 || ea_shape[0] != 2 * hc_dim) {
        throw std::runtime_error("Unexpected workspace_entry.entry_a_t shape");
    }
    entry_rank = (int) ea_shape[1];

    if (!mixer_layers.empty()) {
        const std::string k0 = format("mixer.%d.mix_a_t", mixer_layers[0]);
        if (!sf.has(k0)) {
            throw std::runtime_error("Loop adapter missing " + k0);
        }
        const auto & ma_shape = sf.tensors.at(k0).shape;
        if (ma_shape.size() != 2 || ma_shape[0] != hc_dim) {
            throw std::runtime_error("Unexpected " + k0 + " shape");
        }
        mixer_rank = (int) ma_shape[1];
    }

    // Count how many pass.{p}.workspace_entry.gs_tanh slots exist
    int n_slots = 0;
    while (sf.has(format("pass.%d.workspace_entry.gs_tanh", n_slots + 1))) {
        ++n_slots;
    }
    if (n_slots < 1) {
        throw std::runtime_error("Loop adapter has no pass.1.workspace_entry.gs_tanh tensor");
    }
    bundle_num_passes = n_slots + 1;

    if (num_passes > bundle_num_passes) {
        throw std::runtime_error(format(
                "Requested --loop-passes %d exceeds adapter bundle depth %d (untrained pass extrapolation disabled)",
                num_passes, bundle_num_passes));
    }

    loaded = true;

    std::string pb_log = "off";
    if (loop_pullback_active) {
        if (num_passes < 2) {
            LLAMA_LOG_WARN("%s: --loop-pullback set with T=%d (< 2); disabling under T=1 stock control\n",
                    __func__, num_passes);
            loop_pullback_active = false;
            loop_pullback_coeffs.clear();
        } else {
            pb_log.clear();
            for (size_t i = 0; i < loop_pullback_coeffs.size(); ++i) {
                if (i > 0) pb_log += ",";
                pb_log += format("%.6f", loop_pullback_coeffs[i]);
            }
            if (num_passes != 2) {
                LLAMA_LOG_WARN("%s: --loop-pullback active at T=%d (note: b2plus preset was calibrated for T=2)\n",
                        __func__, num_passes);
            }
        }
    }

    LLAMA_LOG_INFO("%s: loaded Qwen4 loop adapter '%s' | T=%d (bundle T=%d) core=L%d..L%d (%d layers -> effective %dL) "
                   "mixers=%zu entry_r=%d mixer_r=%d s_hat=%s delta_rms_match=%s cd_omega=%.3f (ref=%s, rms=%s) pullback=[%s]\n",
            __func__, st_path.c_str(), num_passes, bundle_num_passes,
            core_start, core_end - 1, core_end - core_start,
            (int) hparams.n_layer() + (num_passes - 1) * (core_end - core_start),
            mixer_layers.size(), entry_rank, mixer_rank,
            s_hat_rms_match ? "rms_match" : "mul_ref_rms",
            delta_rms_match ? "true" : "false",
            loop_cd_omega,
            loop_cd_ref_first ? "first" : "prev",
            loop_cd_rms_per_stream ? "per_stream" : "global",
            pb_log.c_str());

    if (num_passes <= 1) {
        // T=1 exact A/B control (active() == false, zero extra weight RAM allocated)
        return true;
    }

    // 3. Create tensor headers on the Core layer's backend buffer type
    const int n_active_slots = num_passes - 1;
    const size_t n_tensors_est = 4
        + (loop_pullback_active ? 1 : 0)
        + 3 * mixer_layers.size()
        + (size_t) n_active_slots * (2 + 2 * mixer_layers.size());

    ggml_init_params gparams = {
        /*.mem_size   =*/ (n_tensors_est + 16) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_weights = ggml_init(gparams);
    if (!ctx_weights) {
        throw std::runtime_error("Failed to create ggml_context for loop adapter weights");
    }

    entry_norm_s_1p = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
    entry_norm_a_1p = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
    entry_a         = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, 2 * hc_dim, entry_rank);
    entry_b         = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, entry_rank, hc_dim);
    ggml_set_name(entry_norm_s_1p, "loop.entry.norm_s_1p");
    ggml_set_name(entry_norm_a_1p, "loop.entry.norm_a_1p");
    ggml_set_name(entry_a,         "loop.entry.a");
    ggml_set_name(entry_b,         "loop.entry.b");
    if (loop_pullback_active) {
        pullback_c = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, 1, hc_count);
        ggml_set_name(pullback_c, "loop.pullback_c");
    }

    mixers.clear();
    for (int lid : mixer_layers) {
        mixer_weights mw;
        mw.norm_1p = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
        mw.mix_a   = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hc_dim, mixer_rank);
        mw.mix_b   = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, mixer_rank, hc_dim);
        ggml_format_name(mw.norm_1p, "loop.mixer.%d.norm_1p", lid);
        ggml_format_name(mw.mix_a,   "loop.mixer.%d.mix_a",   lid);
        ggml_format_name(mw.mix_b,   "loop.mixer.%d.mix_b",   lid);
        mixers.emplace(lid, mw);
    }

    passes.clear();
    passes.resize((size_t) n_active_slots);
    for (int s = 0; s < n_active_slots; ++s) {
        const int p = s + 1;
        auto & pg = passes[(size_t) s];
        pg.entry_gs_tanh = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
        pg.entry_gm_eff  = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
        ggml_format_name(pg.entry_gs_tanh, "loop.p%d.entry.gs", p);
        ggml_format_name(pg.entry_gm_eff,  "loop.p%d.entry.gm", p);

        for (int lid : mixer_layers) {
            pass_mixer_gates pm;
            pm.gamma_eff           = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
            pm.one_plus_dkappa_eff = ggml_new_tensor_2d(ctx_weights, GGML_TYPE_F32, hidden_size, hc_count);
            ggml_format_name(pm.gamma_eff,           "loop.p%d.m%d.gamma", p, lid);
            ggml_format_name(pm.one_plus_dkappa_eff, "loop.p%d.m%d.1pdk",  p, lid);
            pg.mixers.emplace(lid, pm);
        }
    }

    weights_buft = select_buft_fn ? select_buft_fn(core_start) : ggml_backend_cpu_buffer_type();
    if (!weights_buft) {
        weights_buft = ggml_backend_cpu_buffer_type();
    }

    if (no_alloc) {
        // Mirror llama_model::load_tensors no_alloc: attach a 0-byte dummy WEIGHTS buffer so graph_reserve
        // never treats adapter weights as compute inputs, and report exact byte size to memory_breakdown().
        alloc_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_weights, weights_buft);
        buf_weights = ggml_backend_buft_alloc_buffer(weights_buft, 0);
        if (!buf_weights) {
            throw std::runtime_error("Failed to create dummy buffer for loop adapter weights");
        }
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights); t != nullptr; t = ggml_get_next_tensor(ctx_weights, t)) {
            t->buffer = buf_weights;
        }
        return true;
    }

    buf_weights = ggml_backend_alloc_ctx_tensors_from_buft(ctx_weights, weights_buft);
    if (!buf_weights) {
        throw std::runtime_error(format("Failed to allocate %s backend buffer for loop adapter weights",
                ggml_backend_buft_name(weights_buft)));
    }
    ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    alloc_bytes = ggml_backend_buffer_get_size(buf_weights);

    // 4. Upload tensor data via ggml_backend_tensor_set (backend-agnostic: CPU, CUDA, Metal, Vulkan)
    std::ifstream fin(st_path, std::ios::binary);
    if (!fin) {
        throw std::runtime_error("Failed to reopen safetensors for reading: " + st_path);
    }

    upload_f32_transform(entry_norm_s_1p, sf.read_f32(fin, "workspace_entry.norm_s.weight"), fn_one_plus);
    upload_f32_transform(entry_norm_a_1p, sf.read_f32(fin, "workspace_entry.norm_a.weight"), fn_one_plus);
    upload_transposed_2d(entry_a, sf.read_f32(fin, "workspace_entry.entry_a_t"), 2 * hc_dim, entry_rank);
    upload_transposed_2d(entry_b, sf.read_f32(fin, "workspace_entry.entry_b_t"), entry_rank, hc_dim);
    if (loop_pullback_active && pullback_c) {
        ggml_backend_tensor_set(pullback_c, loop_pullback_coeffs.data(), 0, loop_pullback_coeffs.size() * sizeof(float));
    }

    for (int lid : mixer_layers) {
        auto & mw = mixers.at(lid);
        upload_f32_transform(mw.norm_1p, sf.read_f32(fin, format("mixer.%d.norm.weight", lid)), fn_one_plus);
        upload_transposed_2d(mw.mix_a,   sf.read_f32(fin, format("mixer.%d.mix_a_t", lid)),     hc_dim, mixer_rank);
        upload_transposed_2d(mw.mix_b,   sf.read_f32(fin, format("mixer.%d.mix_b_t", lid)),     mixer_rank, hc_dim);
    }

    const bool apply_tanh_on_raw = delta_rms_match && !sushi_compat;

    for (int s = 0; s < n_active_slots; ++s) {
        const int p = s + 1;
        auto & pg = passes[(size_t) s];

        upload_f32_transform(pg.entry_gs_tanh,
                sf.read_f32(fin, format("pass.%d.workspace_entry.gs_tanh", p)), nullptr);

        const std::string gm_tanh_k = format("pass.%d.workspace_entry.gm_tanh", p);
        if (delta_rms_match && sf.has(gm_tanh_k)) {
            upload_f32_transform(pg.entry_gm_eff, sf.read_f32(fin, gm_tanh_k), nullptr);
        } else {
            upload_f32_transform(pg.entry_gm_eff,
                    sf.read_f32(fin, format("pass.%d.workspace_entry.gm", p)),
                    apply_tanh_on_raw ? fn_tanh : nullptr);
        }

        for (int lid : mixer_layers) {
            auto & pm = pg.mixers.at(lid);

            const std::string g_tanh_k = format("pass.%d.mixer.%d.gamma_tanh", p, lid);
            if (delta_rms_match && sf.has(g_tanh_k)) {
                upload_f32_transform(pm.gamma_eff, sf.read_f32(fin, g_tanh_k), nullptr);
            } else {
                upload_f32_transform(pm.gamma_eff,
                        sf.read_f32(fin, format("pass.%d.mixer.%d.gamma", p, lid)),
                        apply_tanh_on_raw ? fn_tanh : nullptr);
            }

            const std::string dk_tanh_k = format("pass.%d.mixer.%d.one_plus_dkappa_tanh", p, lid);
            if (delta_rms_match && sf.has(dk_tanh_k)) {
                upload_f32_transform(pm.one_plus_dkappa_eff, sf.read_f32(fin, dk_tanh_k), nullptr);
            } else {
                upload_f32_transform(pm.one_plus_dkappa_eff,
                        sf.read_f32(fin, format("pass.%d.mixer.%d.one_plus_dkappa", p, lid)),
                        apply_tanh_on_raw ? fn_one_plus_tanh_dk : nullptr);
            }
        }
    }

    size_t n_actual = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights); t != nullptr; t = ggml_get_next_tensor(ctx_weights, t)) {
        ++n_actual;
    }
    const double mb = (double) alloc_bytes / (1024.0 * 1024.0);
    LLAMA_LOG_INFO("%s: loop adapter %s WEIGHTS buffer allocated: %.2f MiB (%zu F32 tensors)\n",
            __func__, ggml_backend_buft_name(weights_buft), mb, n_actual);

    return true;
}

// ============================================================================
// Graph builders (FP32 reference match to looped_qwen_next / mlx_sidecar.py)
// ============================================================================

ggml_tensor * llama_modchip_loop_adapter::build_rms_match(
        ggml_context * ctx0,
        ggml_tensor *  src,
        ggml_tensor *  ref) const {
    ggml_tensor * ref_sq   = ggml_sqr(ctx0, ref);
    ggml_tensor * ref_sum  = ggml_sum_rows(ctx0, ref_sq);
    ggml_tensor * ref_ms   = ggml_scale_bias(ctx0, ref_sum, 1.0f / (float) ref->ne[0], eps);
    ggml_tensor * ref_rms  = ggml_sqrt(ctx0, ref_ms);
    ggml_tensor * src_norm = ggml_rms_norm(ctx0, src, eps);
    return ggml_mul(ctx0, src_norm, ref_rms);
}

ggml_tensor * llama_modchip_loop_adapter::build_workspace_entry(
        ggml_context * ctx0,
                 int   pass_idx,
         ggml_tensor * anchor,
         ggml_tensor * s_prev) const {
    const int64_t n_embd = hidden_size;
    const int64_t hc     = hc_count;
    const int64_t hc_dim = n_embd * hc;
    const int64_t nt     = anchor->ne[2];
    const auto & pg      = passes[(size_t) pass_slot(pass_idx)];

    ggml_tensor * ns = ggml_mul(ctx0, ggml_rms_norm(ctx0, s_prev, eps), entry_norm_s_1p);
    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, eps), entry_norm_a_1p);

    ggml_tensor * ref_ms  = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, anchor)), 1.0f / (float) n_embd, eps);
    ggml_tensor * ref_rms = ggml_sqrt(ctx0, ref_ms);

    ggml_tensor * s_hat = s_hat_rms_match
        ? ggml_mul(ctx0, ggml_rms_norm(ctx0, ns, eps), ref_rms)
        : ggml_mul(ctx0, ns, ref_rms);

    ggml_tensor * ns_flat = ggml_reshape_2d(ctx0, ns, hc_dim, nt);
    ggml_tensor * na_flat = ggml_reshape_2d(ctx0, na, hc_dim, nt);
    ggml_tensor * cat_in  = ggml_concat(ctx0, ns_flat, na_flat, 0);

    ggml_tensor * delta_h = ggml_mul_mat(ctx0, entry_a, cat_in);
    ggml_tensor * delta_f = ggml_mul_mat(ctx0, entry_b, delta_h);
    ggml_tensor * delta   = ggml_reshape_3d(ctx0, delta_f, n_embd, hc, nt);

    if (delta_rms_match) {
        delta = ggml_mul(ctx0, ggml_rms_norm(ctx0, delta, eps), ref_rms);
    }

    ggml_tensor * s_term = ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), pg.entry_gs_tanh);
    ggml_tensor * m_term = ggml_mul(ctx0, delta, pg.entry_gm_eff);
    return ggml_add(ctx0, anchor, ggml_add(ctx0, s_term, m_term));
}

ggml_tensor * llama_modchip_loop_adapter::build_cross_pass_mixer(
        ggml_context * ctx0,
                 int   pass_idx,
                 int   il,
         ggml_tensor * h_cur,
         ggml_tensor * m_src) const {
    auto it_w = mixers.find(il);
    if (it_w == mixers.end()) {
        return h_cur;
    }
    const auto & mw = it_w->second;
    const auto & pg = passes[(size_t) pass_slot(pass_idx)];
    const auto & pm = pg.mixers.at(il);

    const int64_t n_embd = hidden_size;
    const int64_t hc     = hc_count;
    const int64_t hc_dim = n_embd * hc;
    const int64_t nt     = h_cur->ne[2];

    ggml_tensor * u       = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_src, eps), mw.norm_1p);
    ggml_tensor * u_flat  = ggml_reshape_2d(ctx0, u, hc_dim, nt);
    ggml_tensor * delta_h = ggml_mul_mat(ctx0, mw.mix_a, u_flat);
    ggml_tensor * delta_f = ggml_mul_mat(ctx0, mw.mix_b, delta_h);
    ggml_tensor * delta   = ggml_reshape_3d(ctx0, delta_f, n_embd, hc, nt);

    if (delta_rms_match) {
        delta = build_rms_match(ctx0, delta, h_cur);
    }

    ggml_tensor * scaled_h = ggml_mul(ctx0, h_cur, pm.one_plus_dkappa_eff);
    ggml_tensor * scaled_d = ggml_mul(ctx0, delta, pm.gamma_eff);
    return ggml_add(ctx0, scaled_h, scaled_d);
}

ggml_tensor * llama_modchip_loop_adapter::build_loop_cd(
        ggml_context * ctx0,
         ggml_tensor * s_final,
         ggml_tensor * s_ref) const {
    if (loop_cd_omega == 0.0f) {
        return s_final;
    }

    ggml_tensor * diff = ggml_sub(ctx0, s_final, s_ref);
    ggml_tensor * ext  = ggml_add(ctx0, s_final, ggml_scale(ctx0, diff, loop_cd_omega));

    if (!loop_cd_rms_match) {
        return ext;
    }

    if (loop_cd_rms_per_stream) {
        return build_rms_match(ctx0, ext, s_final);
    }

    const int64_t n_embd = s_final->ne[0];
    const int64_t hc     = s_final->ne[1];
    const int64_t nt     = s_final->ne[2];
    ggml_tensor * ext_f  = ggml_reshape_2d(ctx0, ext,     n_embd * hc, nt);
    ggml_tensor * ref_f  = ggml_reshape_2d(ctx0, s_final, n_embd * hc, nt);
    ggml_tensor * out_f  = build_rms_match(ctx0, ext_f, ref_f);
    return ggml_reshape_3d(ctx0, out_f, n_embd, hc, nt);
}

ggml_tensor * llama_modchip_loop_adapter::build_loop_pullback(
        ggml_context * ctx0,
         ggml_tensor * s_final,
         ggml_tensor * s_penultimate) const {
    if (!loop_pullback_active || !pullback_c) {
        return s_final;
    }

    // Per-stream linear pullback at Coda entry (HanaLLM B2+):
    //   R_out[s] = h_T[s] + c_s * (h_T[s] - h_{T-1}[s]) = (1 + c_s) h_T[s] - c_s h_{T-1}[s]
    ggml_tensor * diff = ggml_sub(ctx0, s_final, s_penultimate);
    return ggml_add(ctx0, s_final, ggml_mul(ctx0, diff, pullback_c));
}
