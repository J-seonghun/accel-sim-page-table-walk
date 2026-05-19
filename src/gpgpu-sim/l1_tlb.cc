#include <algorithm>

#include "l1_tlb.h"
#include "gpu-sim.h"

l1_tlb::l1_tlb(gpgpu_sim *gpu, unsigned sid, bool enabled, unsigned num_sets, unsigned assoc, 
               unsigned banks, unsigned latency, unsigned l1_mshr_entries, //0316
               unsigned page_shift, int tlb_mode) 
    : m_gpu(gpu), m_sid(sid), m_enabled(enabled), m_ideal(tlb_mode == 1),
    m_num_sets(num_sets), m_assoc(assoc), m_l1_mshr_entry(tlb_mode == 1 ? UINT_MAX : l1_mshr_entries),
    m_banks(banks), m_latency(latency),
    m_page_shift(page_shift), m_cur_cycle(0), m_hits(0), m_misses(0), m_fills(0), 
    m_coalesced_accesses(0), m_capacity_misses(0), m_debug_total_access_calls(0),
    m_bank_queue_full_stalls(0), m_mshr_full_stalls(0)
    { m_entries.resize(num_sets, std::vector<tlb_entry>(assoc, {false, 0, 0})); 
      m_latency_queue.resize(m_banks); // 0316
}

bool l1_tlb::probe(new_addr_type addr) {
    if (!m_enabled) return true;
    
    new_addr_type vpn = addr >> m_page_shift;

    if (m_ideal) {
        bool hit = m_ideal_entries.count(vpn) > 0;
        // if (!hit) m_misses++;
        return hit;
    }

    // Realistic mode
    unsigned set_idx = vpn % m_num_sets;
    for (unsigned i = 0; i < m_assoc; i++) {
        if (m_entries[set_idx][i].valid && m_entries[set_idx][i].vpn == vpn) {
            for (unsigned j = 0; j < m_assoc; j++)
                m_entries[set_idx][j].lru++;
            m_entries[set_idx][i].lru = 0;
            // m_hits++;
            return true;
        }
    }
    // m_misses++;
    return false;
}

// 0329: enqueue a mem_fetch to the pending replay queue for the given VPN
void l1_tlb::add_replay(new_addr_type vpn, mem_fetch *mf, bool bypass_l1d) {
    m_replay_pending[vpn].push_back({mf, bypass_l1d});
}

void l1_tlb::fill(new_addr_type vpn) {
    if (!m_enabled) return;

    // 0329: move all pending replay entries for this VPN to the ready queue
    auto it = m_replay_pending.find(vpn);
    if (it != m_replay_pending.end()) {
        for (auto &entry : it->second)
            m_replay_ready.push_back(entry);
        m_replay_pending.erase(it);
    }

    if (m_ideal) {
        m_ideal_entries.insert(vpn);
        // m_fills++;
        return;
    }

    // Realistic mode
    unsigned set_idx = vpn % m_num_sets;
    for (unsigned i = 0; i < m_assoc; i++) {
        if (!m_entries[set_idx][i].valid) {
            m_entries[set_idx][i] = {true, vpn, 0};
            for (unsigned j = 0; j < m_assoc; j++)
                if (j != i) m_entries[set_idx][j].lru++;
            // m_fills++;
            // Mark as hit_ready so the waiting warp bypasses the latency queue
            // on its next access() call, avoiding an artificial retry-hit count.
            m_hit_ready.insert(vpn);
            return;
        }
    }

    unsigned victim = 0;
    unsigned max_lru = 0;
    for (unsigned i = 0; i < m_assoc; i++) {
        if (m_entries[set_idx][i].lru > max_lru) {
            max_lru = m_entries[set_idx][i].lru;
            victim = i;
        }
        //m_entries[set_idx][i].lru++; double check for lru update on fill vs probe -> only update on probe
    }
    m_entries[set_idx][victim] = {true, vpn, 0};
    m_capacity_misses++;
    // m_fills++;
    // Mark as hit_ready so the waiting warp bypasses the latency queue
    // on its next access() call, avoiding an artificial retry-hit count.
    m_hit_ready.insert(vpn);
}
// 0317
// check the given VPN hit or miss
mem_stage_stall_type l1_tlb::access(new_addr_type addr) {
    m_cur_cycle = m_gpu->gpu_sim_cycle;
    if (!m_enabled) return NO_RC_FAIL;
    // debug call count
    m_debug_total_access_calls++;
    new_addr_type vpn = addr >> m_page_shift;

    // Ideal mode: already-translated VPNs bypass the bank latency queue entirely.
    // Only cold misses (VPN not yet in m_ideal_entries) go through the walk path.
    if (m_ideal && m_ideal_entries.count(vpn)) {
        m_stats->m_num_tlb_accesses[m_sid]++;
        m_stats->m_num_tlb_hits[m_sid]++;
        // m_hits++;
        return NO_RC_FAIL;
    }

    if (m_hit_ready.count(vpn)) {
        m_hit_ready.erase(vpn);
        m_stats->m_num_tlb_accesses[m_sid]++;
        m_stats->m_num_tlb_hits[m_sid]++;
        return NO_RC_FAIL;
    }
    else if (m_mshr->probe(vpn)) { // already in mshr, just wait
        m_stats->m_num_tlb_accesses[m_sid]++;
        m_coalesced_accesses++;
        return TLB_STALL;
    }
    else if (m_in_flight.count(vpn)) { // already in flight, just wait
        m_stats->m_num_tlb_accesses[m_sid]++;
        m_coalesced_accesses++;
        return TLB_STALL;
    }
    else {
        unsigned bank = vpn % m_banks;
        if (m_latency_queue[bank].size() >= m_l1_mshr_entry) {
            m_bank_queue_full_stalls++;
            // bank queue full, stall and try again next cycle
            return BK_CONF;
        }
        m_latency_queue[bank].push_back({vpn, m_sid, m_cur_cycle + m_latency, false});
        m_in_flight.insert(vpn);
        return TLB_STALL;
    }
}

void l1_tlb::cycle() { // corresponds to latency queue
    m_cur_cycle = m_gpu->gpu_sim_cycle;
    for (unsigned b = 0; b < m_banks; b++) {
        if (m_latency_queue[b].empty()) continue;
        
        l1_req_t &req = m_latency_queue[b].front();
        if (req.ready_cycle > m_cur_cycle) continue;

        new_addr_type vpn = req.vpn;
        //m_in_flight.erase(vpn); // 0331: deadlock fix: big dataset size
        if (req.access_counted) {
            // This request has already been counted as an access, so we won't increment m_stats->m_num_tlb_accesses again.
        } else {
            // Count this request as a new access. If it turns out to be a hit, it won't be counted as a miss.
            m_stats->m_num_tlb_accesses[m_sid]++;
            req.access_counted = true; // mark that we've counted this access for stats
        }

        if (probe(vpn << m_page_shift)) { // L1 TLB hit
            m_in_flight.erase(vpn); // 0331: deadlock fix: erase when hit in latency queue
            m_stats->m_num_tlb_hits[m_sid]++;
            // m_hit_ready.insert(vpn); // 0407: no need to mark hit_ready on hits from the latency queue
            // 0329 fix: drain replay entries waiting on this VPN (hit in bank latency queue)
            // Without this, warps that received TLB_STALL for an already-cached VPN
            // would have their replay entries stuck forever in m_replay_pending,
            // causing a deadlock (pending_writes never decrements).
            auto it = m_replay_pending.find(vpn);
            if (it != m_replay_pending.end()) {
                for (auto &entry : it->second)
                    m_replay_ready.push_back(entry);
                m_replay_pending.erase(it);
            }
            m_latency_queue[b].pop_front();
        }
        else { // L1 TLB miss, send request to L2 TLB
            //m_stats->m_num_tlb_misses[m_sid]++;
            if (m_mshr->probe(vpn)) {
                // already in mshr, just pop
                m_in_flight.erase(vpn); // 0331: deadlock fix: big dataset size if the request is already in the MSHR, erase
                m_latency_queue[b].pop_front();
            }
            else if (m_mshr->full()) {
                // mshr full, stall and try again next cycle
                m_mshr_full_stalls++;
                continue;
            }
            else {
                m_in_flight.erase(vpn); // 0331: deadlock fix: erase when success to fill the request to mshr
                // send to l2 tlb
                m_mshr->add(vpn);
                m_l2_tlb->receive_miss(vpn, m_sid);
                m_latency_queue[b].pop_front();
            }
        }
    }
    //m_cur_cycle++;
}