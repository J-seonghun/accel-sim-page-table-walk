#ifndef L2_TLB_H
#define L2_TLB_H

#include <vector>
#include <list>
#include <deque>
#include <map>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <climits>

#include "gpu-cache.h"
#include "mem_fetch.h"

#include "ptw.h"
#include "tlb_mshr.h"

class l1_tlb;  // forward declaration — breaks circular include with l1_tlb.h

class l2_tlb {
public:
    l2_tlb();
    void init(gpgpu_sim *gpu, unsigned num_sets, unsigned assoc, 
                unsigned latency, unsigned l2_mshr_entries,
                unsigned banks,
                unsigned page_fault_latency = 0);
    void cycle();
    void receive_miss(new_addr_type vpn, unsigned sm_id);

    // call after page table walk
    void complete_walk(new_addr_type vpn);

    // L1 TLB/MSHR per each SM
    void register_l1(unsigned sm_id, l1_tlb *tlb, tlb_mshr *mshr);
    void set_ptw(class ptw *p) { m_ptw = p; }

    // stats
    unsigned long long get_hits() const { return m_hits_count; }
    unsigned long long get_misses() const { return m_total_accesses - m_hits_count; }
    unsigned long long get_walks() const { return m_walks_count; }
    void print_at_stats() const;

private:
    bool m_ideal;   // true = unlimited entries

    // Realistic mode
    struct tlb_entry { bool valid; new_addr_type vpn; unsigned lru; };
    std::vector<std::vector<tlb_entry>> m_entries;
    unsigned m_num_sets, m_assoc;

    // Ideal mode
    std::unordered_set<new_addr_type> m_ideal_entries;

    struct l2_req_t {
        new_addr_type vpn;
        unsigned sm_id;
        unsigned long long ready_cycle;
        bool access_counted;
        unsigned long long first_ptw_attempt_cycle;  // cycle when send_walk_request() was first called
        bool ptw_attempted;                          // true once first_ptw_attempt_cycle has been set
        int cold_miss_penalty;  // -1 = not yet determined; >=0 = penalty to pass to PTW (preserved across retries)
    };
    std::vector<std::deque<l2_req_t>> m_latency_queue; // per-bank queue of requests waiting for L2 TLB access (after latency, before hit/miss decision)
    std::list<l2_req_t> m_pending_misses; // waiting requests when all bank queues full
    
    bool probe(l2_req_t &req);
    void fill(new_addr_type vpn);

    unsigned m_latency, m_banks;
    unsigned long long m_cur_cycle;

    class ptw *m_ptw;
    class gpgpu_sim *m_gpu;

    // L2 MSHR: coalesce identical VPN misses in different SMs
    std::map<new_addr_type, std::set<unsigned>> m_l2_mshr;
    unsigned m_l2_mshr_max;

    // pointer per SM
    std::vector<l1_tlb*> m_l1_tlbs;
    std::vector<tlb_mshr*> m_l1_mshrs;

    // stats
    unsigned long long m_hits_count, m_total_accesses, m_walks_count;

    // Page fault / demand paging stats and tracking
    std::unordered_set<new_addr_type> m_allocated_pages;  // tracks allocated VPNs
    unsigned m_page_fault_latency;  // extra cycles on first access to a VPN
    unsigned long long m_page_fault_count;
    unsigned long long m_cold_miss_count;    // first-time VPN accesses
    unsigned long long m_mshr_hit_misses;   // misses where PTW walk already in-flight (coalesced)
    unsigned long long m_capacity_misses;
};

#endif