#include "gpu-sim.h"

#include "l2_tlb.h"
#include "ptw.h"

l2_tlb::l2_tlb() 
    : m_ideal(false), m_num_sets(0), m_assoc(0), m_latency(0), m_banks(0),
      m_cur_cycle(0), m_l2_mshr_max(1024),
      m_ptw(nullptr), m_gpu(nullptr),
      m_hits_count(0), m_total_accesses(0), m_walks_count(0),
      m_page_fault_latency(0), m_page_fault_count(0), m_cold_miss_count(0),
      m_mshr_hit_misses(0) {}

void l2_tlb::init(gpgpu_sim *gpu, unsigned num_sets, unsigned assoc,
                  unsigned latency, 
                  unsigned l2_mshr_entries,
                  unsigned banks,
                  unsigned page_fault_latency) {
    m_gpu = gpu;
    
    m_ideal = (gpu->get_config().sh_tlb_mode == 1);

    m_num_sets = num_sets;
    m_assoc = assoc;
    m_latency = latency;
    m_banks = banks;

    m_l2_mshr_max = (m_ideal) ? UINT_MAX : l2_mshr_entries;  // unlimited MSHR in ideal mode, configurable in realistic mode

    m_entries.resize(m_num_sets, std::vector<tlb_entry>(m_assoc, {false, 0, 0}));
    m_latency_queue.resize(m_banks);
    m_cur_cycle = 0;

    m_page_fault_latency = page_fault_latency;
    m_page_fault_count = 0;
    m_cold_miss_count = 0;
    m_capacity_misses = 0;

    unsigned num_sms = gpu->get_config().num_shader();
    m_l1_tlbs.resize(num_sms, nullptr);
    m_l1_mshrs.resize(num_sms, nullptr);

    printf("SHJ_L2TLB: init ideal=%d sets=%u assoc=%u latency=%u banks=%u mshr_max=%u page_fault_latency=%u\n",
           m_ideal, m_num_sets, m_assoc, m_latency, m_banks, m_l2_mshr_max, m_page_fault_latency);
}

void l2_tlb::register_l1(unsigned sm_id, l1_tlb *tlb, tlb_mshr *mshr) {
    if (sm_id < m_l1_tlbs.size()) {
        m_l1_tlbs[sm_id] = tlb;
        m_l1_mshrs[sm_id] = mshr;
    }
}

bool l2_tlb::probe(l2_req_t &req) {
    new_addr_type vpn = req.vpn;
    if (m_ideal) {
        bool hit = m_ideal_entries.count(vpn) > 0;
        if (hit) m_hits_count++;
        // miss: counted in cycle() via miss_counted flag (same as realistic mode)
        return hit;
    }

    // Realistic mode
    unsigned set_idx = vpn % m_num_sets;
    for (unsigned i = 0; i < m_assoc; i++) {
        if (m_entries[set_idx][i].valid && m_entries[set_idx][i].vpn == vpn) {
            for (unsigned j = 0; j < m_assoc; j++)
                m_entries[set_idx][j].lru++;
            m_entries[set_idx][i].lru=0;
            m_hits_count++;
            return true;
        }
    }
    // m_misses_count is NOT incremented here.
    // It is incremented exactly once per unique request in cycle(), using the
    // miss_counted flag, to avoid double-counting during MSHR-full stall retries.
    return false;
}

void l2_tlb::fill(new_addr_type vpn) {
    if (m_ideal) {
        m_ideal_entries.insert(vpn);
        return;
    }

    // Realistic mode
    unsigned set_idx = vpn % m_num_sets;

    for (unsigned i = 0; i < m_assoc; i++) {
        if (!m_entries[set_idx][i].valid) {
            m_entries[set_idx][i] = {true, vpn, 0};
            for (unsigned j = 0; j < m_assoc; j++)
                if (j != i) m_entries[set_idx][j].lru++;
            return;
        }
    }

    unsigned victim = 0, max_lru = 0;
    for (unsigned i = 0; i < m_assoc; i++) {
        if (m_entries[set_idx][i].lru > max_lru){
            max_lru = m_entries[set_idx][i].lru;
            victim = i;
        }
    }
    m_entries[set_idx][victim] = {true, vpn, 0};
    m_capacity_misses++;
}

void l2_tlb::receive_miss(new_addr_type vpn, unsigned sm_id) {
    m_pending_misses.push_back({vpn, sm_id, 0, false, 0, false, -1});
}

void l2_tlb::cycle() {
    m_cur_cycle = m_gpu->gpu_sim_cycle;
    for (unsigned b = 0; b < m_banks; b++) {
        if (m_latency_queue[b].empty()) continue;

        l2_req_t &req = m_latency_queue[b].front();
        if (req.ready_cycle > m_cur_cycle) continue;

        if (req.access_counted) {
            // This request has already been counted as a miss, so we won't increment m_total_accesses again.
        } else {
            // Count this request as a new access. If it turns out to be a hit, it won't be counted as a miss.
            m_total_accesses++;
            req.access_counted = true; // mark that we've counted this access for stats
        }

        if (probe(req)) { // l2 hit
            if (req.sm_id < m_l1_tlbs.size() && m_l1_tlbs[req.sm_id]) {
                m_l1_tlbs[req.sm_id]->fill(req.vpn);
                m_l1_mshrs[req.sm_id]->remove(req.vpn);
            }
            m_latency_queue[b].pop_front();
        }
        else { // l2 tlb miss
            bool already_pending = m_l2_mshr.count(req.vpn) > 0;

            if (already_pending) {  // already placed in MSHR
                m_l2_mshr[req.vpn].insert(req.sm_id);
                m_mshr_hit_misses++;
                m_latency_queue[b].pop_front();
            }
            else if (m_l2_mshr.size() < m_l2_mshr_max) {
                // Determine cold miss penalty exactly once (preserved across PTW buffer-full retries)
                if (req.cold_miss_penalty < 0) {
                    bool is_cold_miss = (m_allocated_pages.find(req.vpn) == m_allocated_pages.end());
                    if (is_cold_miss) {
                        m_allocated_pages.insert(req.vpn);
                        m_page_fault_count++;
                        m_cold_miss_count++;
                        req.cold_miss_penalty = (int)m_page_fault_latency;
                    } else {
                        req.cold_miss_penalty = 0;
                    }
                }

                // Record cycle of first send_walk_request() attempt to measure queueing delay
                if (!req.ptw_attempted) {
                    req.first_ptw_attempt_cycle = m_cur_cycle;
                    req.ptw_attempted = true;
                }

                // Insert into MSHR before calling send_walk_request so that
                // ideal-mode PTW can call complete_walk() synchronously and find
                // the correct sm_id in m_l2_mshr.
                m_l2_mshr[req.vpn].insert(req.sm_id);
                if (m_ptw->send_walk_request(req.vpn, (unsigned)req.cold_miss_penalty,
                                      req.first_ptw_attempt_cycle)) {
                    m_walks_count++;
                    m_latency_queue[b].pop_front();
                } else {
                    // PTW buffer full → stall (don't pop, retry next cycle)
                    // Undo the MSHR insert since we'll retry next cycle.
                    m_l2_mshr[req.vpn].erase(req.sm_id);
                    if (m_l2_mshr[req.vpn].empty())
                        m_l2_mshr.erase(req.vpn);
                }
            }
            else {
                // MSHR full -> stall (pop x, replay in next cycle)
                // and don't count this request as a new miss again when it retries
                m_pending_misses.push_front(req);
                m_latency_queue[b].pop_front();
            }
        }
    }

    // pending misses -> dispatch to latency queue
    for (unsigned b = 0; b < m_banks; b++) {
        if (m_pending_misses.empty()) break;

        if (m_latency_queue[b].size() >= m_latency) continue;  // NOTE: using m_latency as bank queue capacity (no separate config param)

        l2_req_t req = m_pending_misses.front();
        req.ready_cycle = m_cur_cycle + m_latency;
        // 0403: preserve miss_counted so MSHR-full retries are not double-counted
        // in m_total_accesses. Reset ptw/cold fields so timing is re-measured.
        req.ptw_attempted = false;
        req.cold_miss_penalty = -1;
        m_latency_queue[b].push_back(req);
        m_pending_misses.pop_front();
    }
    //m_cur_cycle++;
} 

void l2_tlb::complete_walk(new_addr_type vpn) {
    fill(vpn);

    if (m_l2_mshr.count(vpn)) {
        for (unsigned sm_id : m_l2_mshr[vpn]) {
            if (sm_id < m_l1_tlbs.size() && m_l1_tlbs[sm_id]) {
                m_l1_tlbs[sm_id]->fill(vpn);
                m_l1_mshrs[sm_id]->remove(vpn);
            }
        }
        m_l2_mshr.erase(vpn);
    }
}

void l2_tlb::print_at_stats() const {
    // Aggregate L1 TLB stats across all SMs
    unsigned long long l1_total_hits = 0, l1_total_accesses = 0, l1_coalesced_accesses = 0, l1_capacity_misses = 0;
    unsigned long long l1_access_total_calls = 0, l1_bank_queue_full_stalls = 0, l1_mshr_full_stalls = 0;
    for (unsigned i = 0; i < m_l1_tlbs.size(); i++) {
        if (m_l1_tlbs[i]) {
            //l1_total_hits   += m_l1_tlbs[i]->get_hits();
            //l1_total_misses += m_l1_tlbs[i]->get_misses();
            //l1_total_fills  += m_l1_tlbs[i]->get_fills();
            l1_total_accesses += m_l1_tlbs[i]->m_stats->m_num_tlb_accesses[i];
            l1_total_hits += m_l1_tlbs[i]->m_stats->m_num_tlb_hits[i];
            l1_coalesced_accesses += m_l1_tlbs[i]->get_coalesced_accesses();
            l1_capacity_misses += m_l1_tlbs[i]->get_capacity_misses();
            l1_bank_queue_full_stalls += m_l1_tlbs[i]->get_bank_queue_full_stalls();
            l1_mshr_full_stalls += m_l1_tlbs[i]->get_mshr_full_stalls();
            // debug l1 tlb access call count
            l1_access_total_calls += m_l1_tlbs[i]->m_debug_total_access_calls;
            //l1_total_misses += l1_total_accesses - l1_total_hits;
        }
    }
    unsigned long long l1_total = l1_total_accesses;
    unsigned long long l2_total = m_total_accesses;

    printf("l1_tlb_total_hits = %llu\n", l1_total_hits);
    printf("l1_tlb_total_misses = %llu\n", l1_total_accesses - l1_total_hits);
    printf("l1_tlb_coalesced_accesses = %llu\n", l1_coalesced_accesses);
    printf("l1_tlb_capacity_misses = %llu\n", l1_capacity_misses);
    printf("l1_tlb_total_accesses = %llu\n", l1_total);
    printf("l1_tlb_hit_rate = %.4f\n",
           l1_total > 0 ? (double)l1_total_hits / l1_total : 0.0);
    printf("l1_tlb_bank_queue_full_stalls = %llu\n", l1_bank_queue_full_stalls);
    printf("l1_tlb_mshr_full_stalls = %llu\n", l1_mshr_full_stalls);

    printf("l2_tlb_total_hits = %llu\n", m_hits_count);
    printf("l2_tlb_total_misses = %llu\n", m_total_accesses - m_hits_count);
    printf("l2_tlb_total_accesses = %llu\n", l2_total);
    printf("l2_tlb_hit_rate = %.4f\n",
           l2_total > 0 ? (double)m_hits_count / l2_total : 0.0);
    printf("l2_tlb_total_walks = %llu\n", m_walks_count);

    // Page fault / cold miss stats (#4)
    printf("l2_tlb_cold_misses = %llu\n", m_cold_miss_count);
    printf("l2_tlb_page_faults = %llu\n", m_page_fault_count);
    printf("l2_tlb_page_fault_latency = %u\n", m_page_fault_latency);
    printf("l2_tlb_allocated_pages = %llu\n", (unsigned long long)m_allocated_pages.size());
    printf("l2_tlb_mshr_hit_misses (coalesced) = %llu\n", m_mshr_hit_misses);
    printf("l2_tlb_capacity_misses = %llu\n", m_capacity_misses);
    if (l2_total > 0) {
        // capacity_misses: eviction-driven misses = total - hits - cold - coalesced
        printf("l2_tlb_hit_rate_excl_cold = %.4f\n",
               (l2_total - m_cold_miss_count) > 0 ? (double)m_hits_count / (l2_total - m_cold_miss_count) : 0.0);
    }

    // PTW stats (includes PWC stats)
    if (m_ptw) m_ptw->print_stats();

    // l1 tlb debug
    printf("l1_tlb_debug_total_access_calls = %llu\n", l1_access_total_calls);
}