// Optional CUPTI collector for the bounded single-scene timing probe (CUDA 12.8).
#include <cupti.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

using Span = std::pair<uint64_t,uint64_t>;
static std::array<std::vector<Span>,3> spans;
static std::array<std::vector<uint64_t>,3> prefix;
static std::mutex lock;
static size_t dropped = 0;
static const CUpti_ActivityKind kinds[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
    CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_SYNCHRONIZATION};

static void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *records) {
    *size = 8u << 20;
    *buf = static_cast<uint8_t*>(std::aligned_alloc(64,*size));
    *records = 0;
}
static void CUPTIAPI complete(CUcontext ctx, uint32_t stream, uint8_t *buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity *r = nullptr;
    while (cuptiActivityGetNextRecord(buf,valid,&r)==CUPTI_SUCCESS) {
        if (r->kind==kinds[0]) {
            auto *s = reinterpret_cast<CUpti_ActivityKernel9*>(r);
            spans[0].emplace_back(uint64_t(s->start),uint64_t(s->end));
        } else if (r->kind==kinds[1]) {
            auto *s = reinterpret_cast<CUpti_ActivityMemcpy6*>(r);
            spans[1].emplace_back(uint64_t(s->start),uint64_t(s->end));
        } else if (r->kind==kinds[2]) {
            auto *s = reinterpret_cast<CUpti_ActivitySynchronization2*>(r);
            if (s->type!=CUPTI_ACTIVITY_SYNCHRONIZATION_TYPE_STREAM_WAIT_EVENT)
                spans[2].emplace_back(uint64_t(s->start),uint64_t(s->end));
        }
    }
    size_t lost=0;
    cuptiActivityGetNumDroppedRecords(ctx,stream,&lost);
    dropped+=lost;
    std::free(buf);
}
static uint64_t CUPTIAPI clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" int activity_start() {
    auto err=cuptiActivityRegisterCallbacks(request,complete);
    if (err!=CUPTI_SUCCESS) return err;
    err=cuptiActivityRegisterTimestampCallback(clock_ns);
    if (err!=CUPTI_SUCCESS) return err;
    for (auto kind:kinds) {
        err=cuptiActivityEnable(kind);
        if (err!=CUPTI_SUCCESS) return err;
    }
    return 0;
}
extern "C" uint64_t activity_clock() {
    return clock_ns();
}
extern "C" int activity_finish() {
    auto err=cuptiActivityFlushAll(0);
    for (auto kind:kinds) cuptiActivityDisable(kind);
    if (err!=CUPTI_SUCCESS) return err;
    for (size_t k=0;k<spans.size();++k) {
        auto &v=spans[k];
        std::fprintf(stderr, "CUPTI kind=%zu records=%zu clock=%llu first=%llu last=%llu\n", k,v.size(),(unsigned long long)clock_ns(),(unsigned long long)(v.empty()?0:v.front().first),(unsigned long long)(v.empty()?0:v.back().second));
        std::sort(v.begin(),v.end());
        size_t n=0;
        for (auto s:v) {
            if (!s.first || s.second<=s.first) continue;
            if (n && s.first<=v[n-1].second) v[n-1].second=std::max(v[n-1].second,s.second);
            else v[n++]=s;
        }
        v.resize(n);
        prefix[k].push_back(0);
        for (auto s:v) prefix[k].push_back(prefix[k].back()+s.second-s.first);
    }
    return dropped || spans[0].empty() ? -1 : 0;
}
static uint64_t accumulated(int k,uint64_t t) {
    const auto &v=spans[k];
    auto it=std::lower_bound(v.begin(),v.end(),Span(t,0));
    size_t n=it-v.begin();
    return prefix[k][n]-(n && v[n-1].second>t ? v[n-1].second-t : 0);
}
extern "C" double active_ms(int k,uint64_t begin,uint64_t end) {
    return 1.e-6*(accumulated(k,end)-accumulated(k,begin));
}
