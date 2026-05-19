#ifndef PWC_H
#define PWC_H

#include <list>
#include <unordered_set>
#include <vector>
#include <unordered_map>
#include "gpu-cache.h"

class gpgpu_sim;

class pwc {
public:
    pwc();
    ~pwc();
    void init(gpgpu_sim *gpu);
    void cycle() {}  // 0402: LRU is maintained by access order, not timestamps.

    // 0402: resolve the next PT level to walk by probing cached upper levels
    // contiguously from max_level toward the leaf. Returns the next uncached
    // level to request; if all cacheable levels hit, returns the leaf level.
    unsigned resolve_next_level(new_addr_type vpn, unsigned max_level,
                                unsigned *num_skipped = nullptr);

    // 0402: record that a walk to walked_level finished, matching reference
    // finishPTW(vpn, ptw_level). Leaf-level completions do not update the PWC.
    void finish_walk(new_addr_type vpn, unsigned walked_level);
    void invalidate_all();
    void print_stats() const;

private:
    class gpgpu_sim *m_gpu;
    bool m_ideal;   // true = unlimited entries

    // 0402: reference-like fully-associative per-level LRU state.
    std::vector<std::list<new_addr_type>> m_table;  // [level - 1], MRU at front

    // 0402: ideal mode tracks tags without size limits.
    std::vector<std::unordered_set<new_addr_type>> m_ideal_table;

    unsigned m_pt_levels;
    std::vector<unsigned> m_capacity; // [level - 1] per-level entry 수
    unsigned m_vpn_bits;

    unsigned m_leaf_level;

    // per-level stats
    unsigned long long m_requests;
    std::vector<unsigned long long> m_hits;
    std::vector<unsigned long long> m_misses;
    std::vector<unsigned long long> m_evictions;

    // helpers
    new_addr_type get_tag(new_addr_type vpn, unsigned level) const;
    bool probe_level(unsigned level, new_addr_type vpn, bool record_stats);
    void insert_level(unsigned level, new_addr_type vpn);
};

#endif
