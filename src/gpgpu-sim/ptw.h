#ifndef PTW_H
#define PTW_H

#include <list>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gpu-cache.h"
#include "pwc.h"
#include "icnt_wrapper.h"

class l2_tlb;
class gpgpu_sim;
class mem_fetch;

class ptw {
public:
    ptw();
    ~ptw();
    void init(gpgpu_sim *gpu);
    void set_l2_tlb(l2_tlb *l2) { m_l2_tlb  = l2; }

    void cycle();
    // returns false if buffer full (stall).
    // 0319: first_request_cycle: when the L2 TLB first attempted send_walk_request() for this VPN (for queueing delay stat)
    bool send_walk_request(new_addr_type vpn, unsigned page_fault_penalty, unsigned long long first_request_cycle);
    void receive_response(mem_fetch *mf);
    void print_stats() const;
    void record_l2_result(bool hit) { if (hit) m_l2_hits++; else m_l2_misses++; }
    // void invalidate_pwc() { m_pwc.invalidate_all(); }

    // getters for external stat collection
    unsigned long long get_total_walks()        const { return m_total_walks; }
    unsigned long long get_total_walk_latency() const { return m_total_walk_latency; }
    unsigned long long get_level_requests()     const { return m_total_level_requests; }
    unsigned long long get_pwc_skipped_levels() const { return m_pwc_skipped_levels; }
    unsigned long long get_buffer_full_stalls() const { return m_buffer_full_stalls; }
    unsigned long long get_l2_hits()            const { return m_l2_hits; }
    unsigned long long get_l2_misses()          const { return m_l2_misses; }
    unsigned long long get_l2_accesses()        const { return m_l2_hits + m_l2_misses; }
    unsigned long long get_dram_requests()      const { return m_l2_misses; }

private:
    // baseline (mode 1): --- multi-level walk state ---
    struct walk_t {
        new_addr_type vpn;
        unsigned current_level;       // next level to request (m_pt_levels = PGD/root, m_leaf_level = PTE/leaf)
        unsigned long long start_cycle;
        unsigned long long issue_ready_cycle;
        unsigned page_fault_penalty;  // extra cycles for page fault (0 if no fault)
        mem_fetch *pending_mf;        // non-null if icnt was full at inject time
        //bool queueing_measured;       // true after first successful icnt push
    };
    std::list<walk_t> m_active_walks;
    struct walk_buffer_entry_t {
        new_addr_type vpn;
        unsigned penalty;
        unsigned long long first_request_cycle;
        bool queueing_counted;             // true once this entry has been marked as waiting
        unsigned long long queueing_start_gpu_cycle; // GPU cycle when walk was first marked as queued
    };
    std::deque<walk_buffer_entry_t> m_walk_buffer; // waiting VPNs when all walkers busy
    
    struct response_entry_t {
        mem_fetch *mf;
        unsigned long long visible_cycle;
    };
    // 0327: leaf translations are committed to the TLB in a later PTW stage.
    struct completion_entry_t {
        new_addr_type vpn;
        unsigned long long ready_cycle;
    };
    // 0327: decouple external send_walk_request() from PTW cycle admission.
    struct walk_arrivial_entry_t {
        new_addr_type vpn;
        unsigned penalty;
        unsigned long long first_request_cycle;
    };
    std::deque<response_entry_t> m_response_queue; // responses from memory, waiting for processing
    std::deque<completion_entry_t> m_completion_queue; // completed walks waiting for L2 TLB notification
    std::deque<walk_arrivial_entry_t> m_walk_arrival_queue; // new walk requests waiting for processing (to separate from direct send_walk_request() calls)

    // Page Walk Cache
    pwc m_pwc;

    // start a walk from buffer or direct call (internal helper)
    // start_cycle: when the walk was first requested (for accurate latency including buffer wait)
    void launch_walk(new_addr_type vpn, unsigned page_fault_penalty, unsigned long long start_cycle);

    // inject a memory request for the given walk's current_level via icnt
    // returns false if icnt is full (caller must retry next cycle)
    bool inject_level_request(walk_t &walk);
    /*
    // extract VPN index bits for a given level
    unsigned extract_vpn_index(new_addr_type vpn, unsigned level) const;
    */

    // fabricate a PT address for a given level+index
    new_addr_type fabricate_pt_addr(new_addr_type vpn, unsigned level) const;

    // 0327
    void process_ready_completions();
    void admit_baseline_arrivals();
    void issue_ready_baseline_walks();
    void process_ready_baseline_responses();
    void promote_buffered_walks();

    unsigned m_leaf_level; // = 1 + (page_shift - 12) / vpn_bits  (1 = PTE/leaf, m_pt_levels = PGD/root)

    // 0323 MPW (mode 2)
    enum walker_status_t { WALKER_IDLE, WALKER_WAITING };


    struct mpw_req_t {
        unsigned long long uid;
        new_addr_type vpn;              // VPN of the walk
        unsigned pl;                    // current page table level
        mem_fetch *pending_mf;          // for retry if ICNT full
        unsigned long long start_cycle; // queued cycle for latency measurement
        //unsigned long long queueing_start_cycle; // when the request started waiting for a walker
        unsigned long long queueing_start_gpu_cycle; // when the request started waiting for a walker (for GPU cycle tracking)
        unsigned page_fault_penalty;
        bool queueing_counted;         // true after first icnt push (queueing delay recorded)
        bool pl_resolved;               // initial PWC probe has been applied
        int assigned_walker;            // -1 while waiting in the global queue
        // [fix] removed issue_ready_cycle: ICNT push now happens immediately in
        // form_mpw_batches() (Walker step), so a separate issue-delay field is
        // unnecessary. Pipeline timing is controlled solely by eligible_cycle.
        unsigned long long eligible_cycle; // batch-eligible only after this cycle

        unsigned queue_entry; // 0403: for split queue mode: position within assigned queue (0-based)

        mpw_req_t() : uid(0), vpn(0), pl(0), pending_mf(nullptr),
                        start_cycle(0), //queueing_start_cycle(0), 
                        queueing_start_gpu_cycle(0), page_fault_penalty(0), 
                        queueing_counted(false), pl_resolved(false),
                        assigned_walker(-1), eligible_cycle(0), queue_entry(0) {}
    };

    struct wst_entry_t {
        walker_status_t status;
        unsigned pl;
        unsigned queue_entry; // index for split queue (if m_mpw_split)
        std::list<unsigned long long> active_req_ids;
        unsigned long long batch_start_cycle;

        wst_entry_t() : status(WALKER_IDLE), pl(0), queue_entry(0), batch_start_cycle(0) {}
        void reset() {
            status = WALKER_IDLE;
            pl = 0;
            active_req_ids.clear();
            batch_start_cycle = 0;
        }
        bool batch_complete() const { return active_req_ids.empty(); }
    };

    struct mpw_arrival_entry_t {
        unsigned long long uid;
    };
    std::deque<mpw_arrival_entry_t> m_mpw_arrivals; // new MPW requests waiting for processing (to separate from direct mpw_send_walk_request() calls)

    // MPW members
    bool m_mpw_monolithic;
    bool m_mpw_split;
    bool m_mpw_enable;
    unsigned m_entries_per_walker;
    unsigned m_max_batch_size;
    unsigned m_mpw_queue_capacity;
    unsigned m_bloom_filter_entries;
    unsigned long long m_next_mpw_req_uid;

    std::unordered_map<unsigned long long, mpw_req_t> m_mpw_reqs;
    std::deque<mpw_req_t> m_mpw_waiting_q;
    std::vector<wst_entry_t> m_wst;

    std::vector<std::deque<mpw_req_t>> m_split_queues; // [entry] for split-queue mode

    // MPW methods
    bool mpw_send_walk_request(new_addr_type vpn, unsigned penalty,
                        unsigned long long first_cycle);
    void mpw_cycle();
    void mpw_form_and_issue_batch(unsigned walker_id); // 0327: form only, no same-cycle issue
    bool mpw_process_response(mem_fetch *mf);
    bool mpw_issue_request(unsigned walker_id, unsigned long long req_uid);
    void mpw_resolve_initial_level(mpw_req_t &req);
    void mpw_reset_walker(unsigned walker_id);

    // 0327
    void admit_mpw_arrivals();
    void issue_ready_mpw_requests();
    void process_ready_mpw_responses();
    void form_mpw_batches();
    
    // MPW stats
    unsigned long long m_mpw_total_batches;
    unsigned long long m_mpw_total_batch_size;
    unsigned long long m_mpw_total_leaf_batch_latency;
    std::vector<unsigned long long> m_mpw_level_batch_count; // [level]
    std::vector<unsigned long long> m_mpw_level_batch_size;  // [level]
    unsigned long long m_mpw_total_leaf_batches; // number of leaf-level batches completed

    // split mode per-queue stats
    std::vector<unsigned long long> m_split_queue_batch_count; // [walker_id]
    std::vector<unsigned long long> m_split_queue_batch_size;  // [walker_id]

    // --- config ---
    unsigned m_pt_levels;
    unsigned m_vpn_bits;
    new_addr_type m_pt_base_addr;
    unsigned m_max_walkers;       // max concurrent walks (sh_ptw_entries)
    unsigned m_max_buffer;        // max walk buffer entries (sh_ptw_buffer_entries)
    unsigned long long m_cur_cycle;
    unsigned m_icnt_src_cluster;  // round-robin source cluster for icnt injection
    l2_tlb *m_l2_tlb;
    gpgpu_sim *m_gpu;
    
    // stats
    unsigned long long m_total_walks;
    unsigned long long m_total_walk_latency;
    unsigned long long m_total_level_requests;
    unsigned long long m_pwc_skipped_levels;
    unsigned long long m_buffer_full_stalls;
    unsigned long long m_total_queueing_delay;  // total cycles spent waiting in walk buffer
    unsigned long long m_queued_walks;           // number of walks that were buffered (not immediate)
    // PTW-originated L2 traffic stats (separated from regular data traffic)
    unsigned long long m_l2_hits;    // PTW requests that hit in L2
    unsigned long long m_l2_misses;  // PTW requests that miss in L2 → go to DRAM
};

#endif
