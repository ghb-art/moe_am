// Isolated cached-attention variant: include the independently audited loader,
// and consume attention scores already produced by the original first().
#include "local_single_cpu_blas_search.cpp"

extern "C" int search_area_cached(void* ptr, int64_t n, const float* m,
    const float* qm, const float* score_a, const uint8_t* va,
    const uint8_t* vm, const uint8_t* value_a, const uint8_t* value_m,
    int a_valid, int m_valid, int online, float* score_m,
    float* masked_scores, uint8_t* mask, int64_t* valid_count,
    int64_t* best_index, float* best_score) {
    auto* ctx=static_cast<Context*>(ptr);
    if (!ctx || n<0 || !valid_count || !best_index || !best_score) return 1;
    if (n && (!m || !qm || (a_valid && !score_a) || !va || !vm ||
        !value_a || !value_m || !score_m || !masked_scores || !mask)) return 2;
    *valid_count=0; *best_index=-1; *best_score=0.0f;
    if (!n) return 0;
    if (m_valid) ctx->sgemv(kRowMajor,kNoTrans,n,64,1.0f,m,64,qm,1,0.0f,score_m,1);
    bool finite_any=false;
    for (int64_t i=0;i<n;++i) {
        const bool valid=va[i] && vm[i] && value_a[i] && value_m[i] && !(online && i==0);
        mask[i]=static_cast<uint8_t>(valid); *valid_count+=valid;
        if (a_valid && m_valid) {
            volatile float sum=score_a[i]+score_m[i];
            float score=sum*0.5f;
            if (!valid) score=-INFINITY;
            masked_scores[i]=score;
            finite_any=finite_any || std::isfinite(score);
        }
    }
    if (!(a_valid && m_valid && finite_any)) return 0;
    int64_t best=0;float value=masked_scores[0];
    for (int64_t i=1;i<n;++i) {
        const float candidate=masked_scores[i];
        if (!std::isnan(value) && (std::isnan(candidate) || candidate>value)) {
            best=i;value=candidate;
        }
    }
    *best_index=best; *best_score=value; return 0;
}
