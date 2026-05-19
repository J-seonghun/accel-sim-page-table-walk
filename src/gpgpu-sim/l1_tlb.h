#ifndef L1_TLB_H
#define L1_TLB_H

#include <cstdint>
#include <cassert>
#include <list>
#include <map>
#include <vector>
#include <deque>
#include <unordered_set>
#include <unordered_map>

#include "gpu-cache.h"   // new_addr_type
#include "stats.h"       // mem_stage_stall_type
#include "l2_tlb.h"
#include "tlb_mshr.h"
#include "shader.h"

// forward declarations — breaks circular include with l2_tlb.h / shader.h
class l2_tlb;
class tlb_mshr;
class shader_core_stats;
class warp_inst_t;
class mem_fetch;
class gpgpu_sim;

class l1_tlb {
public:
    // tlb_mode: 0=bypass, 1=ideal, 2=realistic
    l1_tlb(gpgpu_sim *gpu, unsigned sid, bool enabled, unsigned num_sets, unsigned assoc, unsigned banks,
            unsigned latency, unsigned l1_mshr_entries, // 0316
            unsigned page_shift, int tlb_mode);

    bool probe(new_addr_type addr);
    void fill(new_addr_type vpn);
    bool is_enabled() const { return m_enabled; }

    tlb_mshr *m_mshr;           // 0317
    l2_tlb *m_l2_tlb;
    shader_core_stats *m_stats;
    gpgpu_sim *m_gpu;

    void cycle();
    mem_stage_stall_type access(new_addr_type addr); // call at memory_cycle() per accessing thread, return stall type for that access

    std::unordered_set<new_addr_type> m_hit_ready; // 0317: hit VPN that complted TLB lookup in bank queue
    std::unordered_set<new_addr_type> m_in_flight; // 0317 VPN currently being processed in bank queue (prevent duplicate requests)

    void init(tlb_mshr *mshr, l2_tlb *l2, shader_core_stats *stats) {
        m_mshr = mshr; m_l2_tlb = l2; m_stats = stats;
    }

    unsigned get_banks() const { return m_banks; }

    // 0329: TLB replay queue — mem_fetches waiting for translation to complete
    struct replay_entry_t {
        mem_fetch *mf;
        bool bypass_l1d; // true = send to ICNT directly; false = enqueue to L1D latency queue
    };
    // Add a mem_fetch to the pending replay queue for the given VPN
    void add_replay(new_addr_type vpn, mem_fetch *mf, bool bypass_l1d);
    // Translated mem_fetches ready to be issued to cache/ICNT (processed by ldst_unit)
    std::list<replay_entry_t> m_replay_ready;

    // stat getters
    unsigned long long get_hits() const { return m_hits; }
    unsigned long long get_misses() const { return m_misses; }
    unsigned long long get_fills() const { return m_fills; }
    unsigned long long get_coalesced_accesses() const { return m_coalesced_accesses; }
    unsigned long long get_capacity_misses() const { return m_capacity_misses; }
    unsigned long long get_bank_queue_full_stalls() const { return m_bank_queue_full_stalls; }
    unsigned long long get_mshr_full_stalls() const { return m_mshr_full_stalls; }

    // debug
    unsigned long long m_debug_total_access_calls;

private:
    unsigned m_sid;
    bool m_enabled;
    bool m_ideal;   // true = unlimited entries

    // Realistic mode
    struct tlb_entry { bool valid; new_addr_type vpn; unsigned lru; };
    std::vector<std::vector<tlb_entry>> m_entries; // [set][way]

    unsigned m_num_sets, m_assoc, m_page_shift;
    unsigned m_l1_mshr_entry;

    // Ideal mode
    std::unordered_set<new_addr_type> m_ideal_entries;

    // l1 tlb access latency modeling 0316
    struct l1_req_t { new_addr_type vpn; unsigned sm_id; unsigned long long ready_cycle; bool access_counted; };
    std::vector<std::deque<l1_req_t>> m_latency_queue;
    std::list<l1_req_t> m_pending_misses;

    unsigned m_latency, m_banks;
    unsigned long long m_cur_cycle;

    // 0329: pending replay entries keyed by VPN, waiting for fill()
    std::unordered_map<new_addr_type, std::list<replay_entry_t>> m_replay_pending;

    // stats
    unsigned long long m_hits, m_misses, m_fills;
    unsigned long long m_coalesced_accesses;
    unsigned long long m_capacity_misses;
    unsigned long long m_bank_queue_full_stalls;
    unsigned long long m_mshr_full_stalls;
};

#endif
