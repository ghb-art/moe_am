// CPU search audit candidate. Borrow existing NumPy matrices; no key/value copy.
// An ILP64 cblas_sgemv symbol is resolved ONLY from NumPy's already-loaded
// OpenBLAS via RTLD_NOLOAD. The caller supplies all output/scratch arrays.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <new>
#include <sys/stat.h>

namespace {
using Sgemv = void (*)(int, int, int64_t, int64_t, float, const float*, int64_t,
                        const float*, int64_t, float, float*, int64_t);
struct Context { void* handle; Sgemv sgemv; const char* symbol; const char* object_path; };
constexpr int kRowMajor=101, kNoTrans=111;
}

extern "C" {
void* search_open_loaded(const char* path) {
    if (!path || !*path) return nullptr;
    void* handle=dlopen(path, RTLD_NOW | RTLD_NOLOAD);
    if (!handle) return nullptr;
    const char* names[]={"scipy_cblas_sgemv64_", "cblas_sgemv64_"};
    for (const char* name : names) {
        void* address=dlsym(handle,name);
        if (address) {
            Dl_info info{}; struct stat requested{},resolved{};
            if (!dladdr(address,&info) || !info.dli_fname || stat(path,&requested) || stat(info.dli_fname,&resolved)
                    || requested.st_dev!=resolved.st_dev || requested.st_ino!=resolved.st_ino) {
                dlclose(handle); return nullptr;
            }
            Context* ctx=new (std::nothrow) Context{handle,reinterpret_cast<Sgemv>(address),name,info.dli_fname};
            if (ctx) return ctx;
            dlclose(handle); return nullptr;
        }
    }
    dlclose(handle); return nullptr;
}
const char* search_symbol(void* ptr) {
    auto* ctx=static_cast<Context*>(ptr); return ctx ? ctx->symbol : nullptr;
}
// Offline was scanned first. Coordinates are caller-provided UTF-8 strings;
// the audit wrapper restricts request IDs to ASCII to match Python ordering.
int search_choose(int64_t off_index, float off_score, const char* off_rid, int64_t off_step,
                  int64_t on_index, float on_score, const char* request_id) {
    if (off_index < 0) return on_index < 0 ? -1 : 1;
    if (on_index < 0) return 0;
    if (!off_rid || !request_id) return -2;
    if (on_score > off_score) return 1;
    if (on_score == off_score) {
        int cmp=std::strcmp(request_id,off_rid);
        if (cmp < 0 || (cmp == 0 && on_index < off_step)) return 1;
    }
    return 0;
}
const char* search_resolved_path(void* ptr) {
    auto* ctx=static_cast<Context*>(ptr); return ctx ? ctx->object_path : nullptr;
}
void search_close(void* ptr) {
    auto* ctx=static_cast<Context*>(ptr); if (!ctx) return;
    dlclose(ctx->handle); delete ctx;
}
// Return 0 on success. Scores for invalid query components are undefined and
// must be interpreted as absent. masked_scores is defined only if both keys
// are valid. best=-1 means no finite eligible score, including all-invalid.
int search_area(void* ptr, int64_t n, const float* a, const float* m,
                const float* qa, const float* qm, const uint8_t* va,
                const uint8_t* vm, const uint8_t* value_a, const uint8_t* value_m,
                int a_valid, int m_valid, int online, float* score_a,
                float* score_m, float* masked_scores, uint8_t* mask,
                int64_t* valid_count, int64_t* best_index, float* best_score) {
    auto* ctx=static_cast<Context*>(ptr);
    if (!ctx || n<0 || !valid_count || !best_index || !best_score) return 1;
    if (n && (!a || !m || !qa || !qm || !va || !vm || !value_a || !value_m ||
              !score_a || !score_m || !masked_scores || !mask)) return 2;
    *valid_count=0; *best_index=-1; *best_score=0.0f;
    if (!n) return 0;
    if (a_valid) ctx->sgemv(kRowMajor,kNoTrans,n,64,1.0f,a,64,qa,1,0.0f,score_a,1);
    if (m_valid) ctx->sgemv(kRowMajor,kNoTrans,n,64,1.0f,m,64,qm,1,0.0f,score_m,1);
    bool finite_any=false;
    for (int64_t i=0;i<n;++i) {
        const bool valid=va[i] && vm[i] && value_a[i] && value_m[i] && !(online && i==0);
        mask[i]=static_cast<uint8_t>(valid); *valid_count+=valid;
        if (a_valid && m_valid) {
            // NumPy performs two FP32 operations, not an FMA.
            volatile float sum=score_a[i]+score_m[i];
            float score=sum*0.5f;
            if (!valid) score=-INFINITY;
            masked_scores[i]=score;
            finite_any=finite_any || std::isfinite(score);
        }
    }
    if (!(a_valid && m_valid && finite_any)) return 0;
    // NumPy argmax selects first NaN when one is present, otherwise the first
    // maximum. This deliberately preserves the baseline's valid-NaN edge.
    int64_t best=0;float value=masked_scores[0];
    for (int64_t i=1;i<n;++i) {
        const float candidate=masked_scores[i];
        if (!std::isnan(value) && (std::isnan(candidate) || candidate>value)) {
            best=i;value=candidate;
        }
    }
    *best_index=best; *best_score=value; return 0;
}
}
