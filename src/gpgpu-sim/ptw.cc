#include "ptw.h"
#include "l2_tlb.h"
#include "gpu-sim.h"
#include "mem_fetch.h"
#include "l2cache.h"
#include <algorithm>
#include <climits>

#define PTW_DEBUG 0

ptw::ptw()
    : m_pt_levels(4), m_vpn_bits(9), m_pt_base_addr(0x80000000ULL),
      m_max_walkers(32), m_max_buffer(64),
      m_cur_cycle(0), m_icnt_src_cluster(0), m_l2_tlb(nullptr), m_gpu(nullptr),
      m_total_walks(0), m_total_walk_latency(0),
      m_total_level_requests(0), m_pwc_skipped_levels(0),
      m_buffer_full_stalls(0),
      m_total_queueing_delay(0), m_queued_walks(0),
      m_l2_hits(0), m_l2_misses(0), m_leaf_level(1),
      m_mpw_enable(false), m_entries_per_walker(1), m_max_batch_size(8),
      m_mpw_queue_capacity(0), m_bloom_filter_entries(128),
      m_next_mpw_req_uid(1), m_mpw_total_batches(0),
      m_mpw_total_batch_size(0), m_mpw_total_leaf_batch_latency(0),
      m_mpw_total_leaf_batches(0) {}

ptw::~ptw() {
    // Free any mem_fetch objects held in stalled active walks
    for (auto &walk : m_active_walks) {
        if (walk.pending_mf) {
            delete walk.pending_mf;
            walk.pending_mf = nullptr;
        }
    }
    // Free mem_fetch objects queued in the response queue
    for (auto &entry : m_response_queue) {
        delete entry.mf;
    }
    m_response_queue.clear();
    m_completion_queue.clear();   // 0327
    m_walk_arrival_queue.clear(); // 0327

    // MPW cleanup
    if (m_mpw_enable) {
        for (auto &it : m_mpw_reqs) {
            if (it.second.pending_mf) {
                delete it.second.pending_mf;
                it.second.pending_mf = nullptr;
            }
        }
    }
}

void ptw::init(gpgpu_sim *gpu) {
    m_gpu = gpu;
    m_cur_cycle = 0;
    m_active_walks.clear();       // 0327
    m_walk_buffer.clear();        // 0327
    m_response_queue.clear();     // 0327
    m_completion_queue.clear();   // 0327
    m_walk_arrival_queue.clear(); // 0327

    m_pt_levels    = m_gpu->get_config().sh_ptw_pt_levels;
    m_vpn_bits     = m_gpu->get_config().sh_ptw_vpn_bits;
    m_pt_base_addr = 0x80000000ULL;

    //m_max_walkers  = ideal ? UINT_MAX : m_gpu->get_config().sh_ptw_entries;
    // 0403: m_max_walkers can handle num of split queue entry also when split queue mode is enabled
    m_max_walkers = (m_gpu->get_config().sh_ptw_mode == 1) ? UINT_MAX : m_gpu->get_config().sh_ptw_entries;
    m_max_buffer   = (m_gpu->get_config().sh_ptb_mode == 1) ? UINT_MAX : m_gpu->get_config().sh_ptw_buffer_entries;

    unsigned page_shift = m_gpu->get_config().sh_page_shift();
    // level 1 = PTE (leaf), level m_pt_levels = PGD (root)
    m_leaf_level = 1 + (page_shift - 12) / m_vpn_bits;

    m_pwc.init(gpu);

    m_mpw_monolithic = (m_gpu->get_config().sh_address_translation_mode == 2);
    m_mpw_split = (m_gpu->get_config().sh_address_translation_mode == 3);
    m_mpw_enable = (m_mpw_monolithic || m_mpw_split);

    if (m_mpw_enable) {
        m_mpw_reqs.clear();
        m_mpw_waiting_q.clear();
        //m_mpw_arrivals.clear(); // 0327
        m_next_mpw_req_uid = 1;

        unsigned total_entries = m_gpu->get_config().sh_ptw_pw_queue_size;
        m_mpw_queue_capacity = total_entries;
        m_entries_per_walker = std::max(1U, (total_entries + m_max_walkers - 1) / m_max_walkers);
        m_max_batch_size = m_gpu->get_config().sh_ptw_max_batch_size; // can treat this value as # of entry per PW queue on split queue mode
        m_bloom_filter_entries = m_gpu->get_config().sh_ptw_bloom_filter_entries;

        m_wst.resize(m_max_walkers);
        for (auto &walker : m_wst) walker.reset();

        m_mpw_level_batch_count.assign(m_pt_levels, 0);
        m_mpw_level_batch_size.assign(m_pt_levels, 0);
        m_mpw_total_batches = 0;
        m_mpw_total_batch_size = 0;
        m_mpw_total_leaf_batch_latency = 0;
        m_mpw_total_leaf_batches = 0;

        m_split_queues.clear();
        m_split_queues.resize(m_max_walkers);

        m_split_queue_batch_count.assign(m_max_walkers, 0);
        m_split_queue_batch_size.assign(m_max_walkers, 0);

        printf("SHJ_MPW: walkers=%u queue_capacity=%u entries_per_walker=%u max_batch=%u\n",
            m_max_walkers, m_mpw_queue_capacity, m_entries_per_walker, m_max_batch_size);
    }

    printf("SHJ_PTW: init pt_levels=%u vpn_bits=%u max_walkers=%u max_buffer=%u\n",
           m_pt_levels, m_vpn_bits, m_max_walkers, m_max_buffer);
}

/*
unsigned ptw::extract_vpn_index(new_addr_type vpn, unsigned level) const {
    // level 1 (PTE/leaf) → shift 0 (bottom bits), level 4 (PGD/root) → shift 27 (top bits)
    unsigned shift = m_vpn_bits * (level - m_leaf_level);
    return (vpn >> shift) & ((1 << m_vpn_bits) - 1);
}*/

new_addr_type ptw::fabricate_pt_addr(new_addr_type vpn, unsigned level) const {
    unsigned shift = m_vpn_bits * (level - m_leaf_level);
    new_addr_type combined = vpn >> shift;
    new_addr_type addr = m_pt_base_addr 
                       | ((new_addr_type)level << 40)
                       | ((new_addr_type)combined << 3);
    return addr;
}

// Try to send mf through icnt. Returns true on success, false if icnt full.
static bool try_icnt_push(mem_fetch *mf, unsigned cluster_id, gpgpu_sim *gpu,
                           unsigned long long cur_cycle) {
    unsigned packet_size = mf->get_ctrl_size();  // read: control only
    if (!::icnt_has_buffer(cluster_id, packet_size))
        return false;

    unsigned dest = gpu->getShaderCoreConfig()->mem2device(mf->get_sub_partition_id());
    mf->set_status(IN_ICNT_TO_MEM, gpu->gpu_sim_cycle + gpu->gpu_tot_sim_cycle);
    ::icnt_push(cluster_id, dest, (void *)mf, packet_size);
    return true;
}

bool ptw::inject_level_request(walk_t &walk) {
    new_addr_type pt_addr = fabricate_pt_addr(walk.vpn, walk.current_level);

    mem_access_sector_mask_t sector_mask;
    sector_mask.set(0);
    mem_access_byte_mask_t byte_mask;
    for (unsigned i = 0; i < SECTOR_SIZE; i++) byte_mask.set(i);
    active_mask_t warp_mask;

    mem_access_t access(GLOBAL_ACC_R, pt_addr, SECTOR_SIZE, false,
                        warp_mask, byte_mask, sector_mask, m_gpu->gpgpu_ctx);
    mem_fetch *mf = new mem_fetch(access, READ_PACKET_SIZE,
                                  m_gpu->get_memory_config(), m_cur_cycle);
    mf->set_ptw_info(walk.vpn, walk.current_level);

    if (!try_icnt_push(mf, m_icnt_src_cluster, m_gpu, m_cur_cycle)) {
        // icnt full — hold mf and retry next cycle
        walk.pending_mf = mf;
        return false;
    }

    // advance round-robin source cluster
    m_icnt_src_cluster = (m_icnt_src_cluster + 1) % m_gpu->get_config().num_cluster();
    walk.pending_mf = nullptr;
    m_total_level_requests++;
    return true;
}

// start a walk (assumes walker slot is available)
// start_cycle is when the walk was first requested (may predate launch when buffered)
void ptw::launch_walk(new_addr_type vpn, unsigned page_fault_penalty, unsigned long long start_cycle) {
    walk_t walk;
    walk.vpn = vpn;
    walk.current_level = m_pt_levels;  // start at root (PGD)
    walk.start_cycle = start_cycle;
    walk.issue_ready_cycle = m_cur_cycle + 1;  // 0327: newly admitted walks issue no earlier than the next PTW cycle
    walk.page_fault_penalty = page_fault_penalty;
    walk.pending_mf = nullptr;
    //walk.queueing_measured = false;

    unsigned skipped_levels = 0;  // 0402: reference-like contiguous PWC probe.
    walk.current_level = m_pwc.resolve_next_level(vpn, m_pt_levels, &skipped_levels);
    m_pwc_skipped_levels += skipped_levels;

    m_active_walks.push_back(walk);
}

// return false if buffer full (L2 TLB should stall/retry)
// first_request_cycle: the cycle when the L2 TLB first called send_walk_request() for this VPN.
// If the PTW buffer was full before, the L2 TLB retried multiple cycles; this value
// captures the start of that wait so queueing delay includes buffer-full stall time.
bool ptw::send_walk_request(new_addr_type vpn, unsigned page_fault_penalty, unsigned long long first_request_cycle) {
    if (m_gpu->get_config().sh_ptw_mode == 1) { // ideal mode
        m_total_walks++;
        m_l2_tlb->complete_walk(vpn);
        return true;
    }
    if (m_mpw_enable) return mpw_send_walk_request(vpn, page_fault_penalty, first_request_cycle); // 0323 MPW mode

    // 0327: send_walk_request() now only admits into a PTW arrival queue.
    // size_t total_outstanding = m_active_walks.size() + m_walk_buffer.size() + m_walk_arrival_queue.size();
    if (m_walk_buffer.size() >= m_max_buffer) {
        m_buffer_full_stalls++;
        printf("SHJ_QUEUE: size=%zu capacity=%u\n", m_walk_buffer.size(), m_max_buffer);
        return false;
    }
    //printf("SHJ_QUEUE: size=%zu capacity=%u\n", m_walk_buffer.size(), m_max_buffer);
    /*
    if (total_outstanding >= (size_t)m_max_walkers + m_max_buffer) {
        m_buffer_full_stalls++;
        return false;
    }*/

    m_walk_buffer.push_back({vpn, page_fault_penalty, first_request_cycle, false, 0});
    return true;
}

void ptw::receive_response(mem_fetch *mf) {
    // 0327: memory responses become visible on the next PTW cycle.
    m_response_queue.push_back({mf, m_gpu->gpu_sim_cycle + 1});
}

// 0327
void ptw::process_ready_completions() {
    while (!m_completion_queue.empty() &&
           m_completion_queue.front().ready_cycle <= m_cur_cycle) {
        m_l2_tlb->complete_walk(m_completion_queue.front().vpn);
        m_completion_queue.pop_front();
    }
}

// 0327
/*
void ptw::admit_baseline_arrivals() {
    while (!m_walk_buffer.empty()) {
        auto entry = m_walk_buffer.front();
        m_walk_buffer.pop_front();

        if (m_active_walks.size() < m_max_walkers) {
            launch_walk(entry.vpn, entry.penalty, entry.first_request_cycle);
        } else if (m_walk_buffer.size() < m_max_buffer) {
            m_walk_buffer.push_back({entry.vpn, entry.penalty,
                                     entry.first_request_cycle});
        } else {
            break;
        }
    }
}*/

// 0327
void ptw::issue_ready_baseline_walks() {
    for (auto &walk : m_active_walks) {
        bool need_issue = walk.pending_mf != nullptr;
        need_issue |= (!walk.pending_mf && walk.issue_ready_cycle <= m_cur_cycle);
        if (!need_issue) continue;

        if (walk.pending_mf) {
            if (!try_icnt_push(walk.pending_mf, m_icnt_src_cluster, m_gpu,
                               m_cur_cycle)) {
                walk.issue_ready_cycle = m_cur_cycle + 1;
                break;
            }
            m_icnt_src_cluster =
                (m_icnt_src_cluster + 1) % m_gpu->get_config().num_cluster();
            walk.pending_mf = nullptr;
            walk.issue_ready_cycle = ULLONG_MAX;
            m_total_level_requests++;
            continue;
        }

        if (!inject_level_request(walk)) {
            walk.issue_ready_cycle = m_cur_cycle + 1;
            break;
        }
        walk.issue_ready_cycle = ULLONG_MAX;
    }
}

// 0327
void ptw::process_ready_baseline_responses() {
    while (!m_response_queue.empty() &&
           m_response_queue.front().visible_cycle <= m_cur_cycle) {
        mem_fetch *mf = m_response_queue.front().mf;
        m_response_queue.pop_front();

        new_addr_type vpn = mf->get_ptw_vpn();
        unsigned completed_level = mf->get_ptw_level();

        bool found = false;
        for (auto it = m_active_walks.begin(); it != m_active_walks.end(); ++it) {
            if (it->vpn != vpn) continue;
            found = true;

            if (completed_level > m_leaf_level) {
                m_pwc.finish_walk(vpn, completed_level);  // 0402
                it->current_level = completed_level - 1;
                it->issue_ready_cycle = m_cur_cycle + 1;  // 0327: next-level request is deferred to a later PTW cycle
            } else {
                unsigned long long latency = m_cur_cycle - it->start_cycle;
                latency += it->page_fault_penalty;
                m_total_walk_latency += latency;
                m_total_walks++;
                m_completion_queue.push_back({vpn, m_cur_cycle + 1});  // 0327
                m_active_walks.erase(it);
            }
            break;
        }

        if (!found) {
            printf("SHJ_PTW: WARNING orphan response vpn=0x%llx level=%u cycle=%llu\n",
                   vpn, completed_level, m_cur_cycle);
        }

        delete mf;
    }
}

// 0327
void ptw::promote_buffered_walks() {
    // All walker slots busy: mark every eligible buffer entry as queued (once).
    if (m_active_walks.size() >= m_max_walkers) {
        for (auto &entry : m_walk_buffer) {
            if (!entry.queueing_counted) {
                entry.queueing_counted = true;
                entry.queueing_start_gpu_cycle = m_cur_cycle;
                m_queued_walks++;
            }
        }
        return;
    }

    // Walker slot(s) available: drain buffer into active walks.
    while (!m_walk_buffer.empty() && m_active_walks.size() < m_max_walkers) {
        auto entry = m_walk_buffer.front();
        m_walk_buffer.pop_front();
        if (entry.queueing_counted) {
            // Measure GPU cycles this walk spent waiting for a free walker slot.
            m_total_queueing_delay += (m_cur_cycle - entry.queueing_start_gpu_cycle);
        }
        launch_walk(entry.vpn, entry.penalty, entry.first_request_cycle);
    }
}

void ptw::cycle() {
    m_cur_cycle = m_gpu->gpu_sim_cycle;
    if (m_mpw_enable) {
        mpw_cycle(); // 0323 MPW mode
        return;
    }

    // 0327 Resulting timing (PTW cycles before L2 TLB):
    // GPU cycle N  : L2 TLB calls send_walk_request() → m_walk_arrival_queue
    //                  (ptw.m_cur_cycle already incremented, so issue_ready = m_cur_cycle+1)
    // GPU cycle N+1: admit_baseline_arrivals → launch_walk (issue_ready = N+2)
    //                  issue_ready_baseline_walks: issue_ready=N+2 > N+1 → skip
    // GPU cycle N+2: issue_ready_baseline_walks: issue_ready=N+2 <= N+2 → ICNT push
    //admit_baseline_arrivals();             // admit new arrivals into active_walks
    promote_buffered_walks();              // fill freed walker slots from buffer
    issue_ready_baseline_walks();          // push ICNT for ready active walks
    process_ready_baseline_responses();    // handle memory responses last (may free walker slots
    process_ready_completions();           // notify L2 TLB of completed walks (buffered 1 cycle)

    m_pwc.cycle();
    //m_cur_cycle++;
}

void ptw::mpw_resolve_initial_level(mpw_req_t &req) {
    if (req.pl_resolved) return;

    unsigned max_level = req.pl;  // 0402: do not reset partial walks back to root.
    unsigned skipped_levels = 0;
    req.pl = m_pwc.resolve_next_level(req.vpn, max_level, &skipped_levels);
    m_pwc_skipped_levels += skipped_levels;
    req.pl_resolved = true;
}

void ptw::mpw_reset_walker(unsigned walker_id) {
    m_wst[walker_id].reset();
}

bool ptw::mpw_issue_request(unsigned walker_id, unsigned long long req_uid) {
    (void)walker_id;
    auto req_it = m_mpw_reqs.find(req_uid);
    if (req_it == m_mpw_reqs.end()) return false;

    mpw_req_t &req = req_it->second;
    mem_fetch *mf = req.pending_mf;

    if (!mf) {
        new_addr_type pt_addr = fabricate_pt_addr(req.vpn, req.pl);
        mem_access_sector_mask_t sector_mask;
        sector_mask.set(0);
        mem_access_byte_mask_t byte_mask;
        for (unsigned b = 0; b < SECTOR_SIZE; b++) byte_mask.set(b);
        active_mask_t warp_mask;

        mem_access_t access(GLOBAL_ACC_R, pt_addr, SECTOR_SIZE, false,
                            warp_mask, byte_mask, sector_mask, m_gpu->gpgpu_ctx);
        mf = new mem_fetch(access, READ_PACKET_SIZE,
                           m_gpu->get_memory_config(), m_cur_cycle);
        mf->set_ptw_info(req.vpn, req.pl, req.uid);
    }

    if (!try_icnt_push(mf, m_icnt_src_cluster, m_gpu, m_cur_cycle)) {
        req.pending_mf = mf;
        return false;
    }

    m_icnt_src_cluster = (m_icnt_src_cluster + 1) % m_gpu->get_config().num_cluster();
    req.pending_mf = nullptr;
    m_total_level_requests++;
    return true;
}

bool ptw::mpw_send_walk_request(new_addr_type vpn, unsigned penalty,
                        unsigned long long first_cycle) {
    // 0401: capacity check covers ALL outstanding requests (waiting + in-walker).
    // m_mpw_reqs holds every live request regardless of whether it is queued or
    // currently assigned to a walker.
    if (m_mpw_reqs.size() >= m_mpw_queue_capacity) {
        m_buffer_full_stalls++;

        #if PTW_DEBUG
        printf("SHJ_MPW_QUEUE: waiting_q_size=%zu req_q_size=%zu capacity=%u\n", m_mpw_waiting_q.size(), m_mpw_reqs.size(), m_mpw_queue_capacity);
        #endif

        return false;
    }
    //printf("SHJ_MPW_QUEUE: size=%zu capacity=%u\n", m_mpw_waiting_q.size(), m_mpw_queue_capacity);

    mpw_req_t req;
    req.uid = m_next_mpw_req_uid++;
    req.vpn = vpn;
    req.pl = m_pt_levels;
    req.start_cycle = first_cycle;
    req.page_fault_penalty = penalty;
    // 0327 removed issue_ready_cycle initialization (field removed).
    // eligible_cycle = m_cur_cycle+1: ptw::mpw_cycle() increments m_cur_cycle at the very end,
    // so when L2 TLB calls send_walk_request() (after PTW has already cycled), m_cur_cycle reflects
    // the just-completed PTW cycle. Setting eligible_cycle = m_cur_cycle+2 means this entry
    // can be batched only after one more full PTW cycle (i.e., 2 GPU cycles after arrival).
    req.eligible_cycle = m_gpu->gpu_sim_cycle + 1;

    unsigned queue_id = m_mpw_split ? ((req.uid - 1) / m_entries_per_walker) %m_max_walkers : 0;
    if (m_mpw_split && m_split_queues[queue_id].size() >= m_entries_per_walker) {
        m_buffer_full_stalls++;
        return false;
    }
    m_split_queues[queue_id].push_back(req);
    m_mpw_reqs.emplace(req.uid, req);
    //printf("SHJ_MPW_QUEUE: waiting_q_size=%zu req_q_size=%zu capacity=%u\n", m_mpw_waiting_q.size(), m_mpw_reqs.size(), m_mpw_queue_capacity);
    return true;
}

/*
// 0327
// 0330 dont need a separate arrival queue since waiting_q entries are already gated by eligible_cycle
void ptw::admit_mpw_arrivals() {
    while (!m_mpw_arrivals.empty()) {
        unsigned long long req_uid = m_mpw_arrivals.front().uid;
        m_mpw_arrivals.pop_front();

        auto req_it = m_mpw_reqs.find(req_uid);
        if (req_it == m_mpw_reqs.end()) continue;
        m_mpw_waiting_q.push_back(req_uid);
    }
}
*/

// 0327 issue_ready_mpw_requests: retry-only path.
// First ICNT push for a newly formed batch now happens immediately inside
// form_mpw_batches() (Walker step).  This function only retries requests
// whose previous push was blocked because the ICNT was full (pending_mf != nullptr).
void ptw::issue_ready_mpw_requests() {
    for (unsigned walker = 0; walker < m_max_walkers; walker++) {
        if (m_wst[walker].status != WALKER_WAITING) continue;

        for (auto req_uid : m_wst[walker].active_req_ids) {
            auto req_it = m_mpw_reqs.find(req_uid);
            if (req_it == m_mpw_reqs.end()) continue;

            mpw_req_t &req = req_it->second;
            if (!req.pending_mf) continue; // only retry ICNT-stalled requests

            mpw_issue_request(walker, req_uid);
            // Do not break on failure: different entries use different ICNT clusters
            // (round-robin), so a failure on one entry does not mean all will fail.
        }
    }
}

// 0327
void ptw::process_ready_mpw_responses() {
    while (!m_response_queue.empty() &&
           m_response_queue.front().visible_cycle <= m_cur_cycle) {
        mem_fetch *mf = m_response_queue.front().mf;
        m_response_queue.pop_front();
        if (!mpw_process_response(mf)) {
            printf("SHJ_MPW: WARNING orphan response vpn=0x%llx level=%u uid=%llu cycle=%llu\n",
                   mf->get_ptw_vpn(), mf->get_ptw_level(),
                   mf->get_ptw_req_uid(), m_cur_cycle);
        }
        delete mf;
    }
}

// 0327
void ptw::form_mpw_batches() {
    // Check if any walker is free.
    bool has_idle_walker = false;
    for (auto &w : m_wst)
        if (w.status == WALKER_IDLE) { has_idle_walker = true; break; }

#if PTW_DEBUG
    // Periodically dump MPW state to detect stalls
    if (m_cur_cycle % 10000 == 0 && !m_mpw_waiting_q.empty()) {
        unsigned eligible_wq = 0, eligible_reqs = 0, not_in_reqs = 0;
        for (auto &req : m_mpw_waiting_q) {
            if (req.eligible_cycle <= m_cur_cycle) eligible_wq++;
            auto req_it = m_mpw_reqs.find(req.uid);
            if (req_it == m_mpw_reqs.end()) { not_in_reqs++; continue; }
            if (req_it->second.eligible_cycle <= m_cur_cycle) eligible_reqs++;
        }
        unsigned waiting_walkers = 0;
        for (auto &w : m_wst) if (w.status == WALKER_WAITING) waiting_walkers++;
        printf("SHJ_MPW_STATE: cycle=%llu waiting_q=%zu reqs=%zu eligible_wq=%u eligible_reqs=%u not_in_reqs=%u idle_walker=%d waiting_walkers=%u response_q=%zu completion_q=%zu\n",
               m_cur_cycle, m_mpw_waiting_q.size(), m_mpw_reqs.size(),
               eligible_wq, eligible_reqs, not_in_reqs,
               has_idle_walker ? 1 : 0, waiting_walkers,
               m_response_queue.size(), m_completion_queue.size());
        // Print first 5 waiting_q entries for diagnosis
        unsigned cnt = 0;
        for (auto &req : m_mpw_waiting_q) {
            if (cnt++ >= 5) break;
            auto req_it = m_mpw_reqs.find(req.uid);
            int reqs_assigned = (req_it != m_mpw_reqs.end()) ? req_it->second.assigned_walker : -99;
            unsigned reqs_pl   = (req_it != m_mpw_reqs.end()) ? req_it->second.pl : 0;
            bool     reqs_pres = (req_it != m_mpw_reqs.end()) ? req_it->second.pl_resolved : false;
            printf("  wq[%u] uid=%llu wq_elig=%llu wq_pl=%u wq_plres=%d reqs_pl=%u reqs_plres=%d reqs_assigned=%d\n",
                   cnt-1, req.uid, req.eligible_cycle, req.pl, (int)req.pl_resolved,
                   reqs_pl, (int)reqs_pres, reqs_assigned);
        }
        for (unsigned w = 0; w < m_max_walkers; w++) {
            if (m_wst[w].status == WALKER_WAITING) {
                unsigned pending_count = 0;
                for (auto uid : m_wst[w].active_req_ids) {
                    auto it = m_mpw_reqs.find(uid);
                    if (it != m_mpw_reqs.end() && it->second.pending_mf) pending_count++;
                }
                printf("  walker[%u] pl=%u active_reqs=%zu pending_mf=%u\n",
                       w, m_wst[w].pl, m_wst[w].active_req_ids.size(), pending_count);
            }
        }
    }
#endif

    if (m_mpw_split) {
        for (unsigned w = 0; w < m_max_walkers; w++) {
            if (m_wst[w].status == WALKER_IDLE) {
                mpw_form_and_issue_batch(w);
            }
            else {
                for (auto &req : m_split_queues[w]) {
                    auto req_it = m_mpw_reqs.find(req.uid);
                    if (req_it == m_mpw_reqs.end()) continue;
                    mpw_req_t &r = req_it->second;
                    if (r.eligible_cycle > m_cur_cycle || r.queueing_counted) continue; // not eligible or already counted as waiting
                    r.queueing_counted = true;
                    r.queueing_start_gpu_cycle = m_cur_cycle;
                    m_queued_walks++;
                }
            }
        }
        return;
    }

    if (!has_idle_walker) {
        for (auto &req : m_split_queues[0]) {
            auto req_it = m_mpw_reqs.find(req.uid);
            if (req_it == m_mpw_reqs.end()) continue;
            mpw_req_t &r = req_it->second;
            if (r.eligible_cycle > m_cur_cycle || r.queueing_counted) continue; // not eligible or already counted as waiting
            r.queueing_counted = true;
            r.queueing_start_gpu_cycle = m_cur_cycle;
            m_queued_walks++;
        }
    }

    // Idle walker available: form batches for each.
    for (unsigned walker = 0; walker < m_max_walkers; walker++) {
        if (m_wst[walker].status == WALKER_IDLE)
            mpw_form_and_issue_batch(walker);
    }
}

// 0327 Reversed pipeline stage order (Writeback → Execute → Dispatch → Fetch),
// identical in principle to the shader pipeline.  Each stage only sees results
// produced by upstream stages in *previous* cycles, not the current one.
//
// Pipeline timing (PTW cycles before L2 TLB in each GPU cycle):
// GPU cycle N  : L2 TLB calls mpw_send_walk_request() → m_mpw_arrivals
//                  eligible_cycle = ptw.m_cur_cycle+1 (m_cur_cycle already incremented)
// GPU cycle N+1: [Fetch]   admit_mpw_arrivals  → waiting_q
//                  [Dispatch] form_mpw_batches   → eligible_cycle > m_cur_cycle → skip
// GPU cycle N+2: [Dispatch] form_mpw_batches   → eligible_cycle <= m_cur_cycle
//                             → batch formed + ICNT push attempted (Walker step)
//
// Two key invariants enforced by the ordering:
// 1. process_ready_mpw_responses runs BEFORE form_mpw_batches:
//    a response that re-queues an entry sets eligible_cycle = m_cur_cycle+1,
//    so form_mpw_batches (already past in this cycle) cannot immediately re-batch it.
// 2. admit_mpw_arrivals runs AFTER form_mpw_batches:
//    entries admitted this cycle have eligible_cycle > m_cur_cycle and cannot
//    be picked up by form_mpw_batches until the next cycle.
void ptw::mpw_cycle() {
    process_ready_completions();       // notify L2 TLB of completed walks (1-cycle buffered)

    // handle memory responses
    process_ready_mpw_responses();
    
    issue_ready_mpw_requests();

    // form batch + first ICNT push
    // must run before admit_mpw_arrivals so newly admitted entries (eligible next cycle) 
    // are not immediately batched in the same cycle they arrive.
    form_mpw_batches();

    // admit arrivals into the waiting queue
    // always last; entries admitted here become eligible in a future cycle only.
    //admit_mpw_arrivals();

    m_pwc.cycle();
    //m_cur_cycle++;
}

bool ptw::mpw_process_response(mem_fetch *mf) {
    unsigned long long req_uid = mf->get_ptw_req_uid();
    auto req_it = m_mpw_reqs.find(req_uid);
    if (req_it == m_mpw_reqs.end()) return false;

    mpw_req_t &req = req_it->second;
    int walker_id = req.assigned_walker;
    if (walker_id < 0 || walker_id >= (int)m_wst.size()) return false;

    wst_entry_t &walker = m_wst[walker_id];
    walker.active_req_ids.remove(req_uid);

    unsigned completed_pl = mf->get_ptw_level();
    if (completed_pl > m_leaf_level) {
        m_pwc.finish_walk(req.vpn, completed_pl);
        req.pl = completed_pl - 1;         // advance to next level
        req.pl_resolved = true;            // skip PWC re-probe; next level already known.
        req.assigned_walker = -1;
        req.pending_mf = nullptr;
        req.queueing_counted = false;      // reset so re-queued entry can be detected as waiting again
        req.queueing_start_gpu_cycle = 0;
        req.eligible_cycle = m_cur_cycle + 1;
        // 0401: push a copy of m_mpw_reqs entry (now updated) so waiting_q is in sync.
        // The seed loop now reads m_mpw_reqs directly, so the waiting_q copy is only
        // used for iteration order and eligible_cycle gating.
        // 0403: add branch for split queue mode
        unsigned queue_id = m_mpw_split ? ((req.uid - 1) / m_entries_per_walker) % m_max_walkers : 0;
        m_split_queues[queue_id].push_back(req);
    } else {
        unsigned long long latency = m_cur_cycle - req.start_cycle;
        latency += req.page_fault_penalty;
        m_total_walk_latency += latency;
        m_total_walks++;
        m_completion_queue.push_back({req.vpn, m_cur_cycle + 1}); // 0327

        if (req.pending_mf) {
            delete req.pending_mf;
            req.pending_mf = nullptr;
        }

        auto &q = m_split_queues[m_mpw_split ? ((req.uid - 1) / m_entries_per_walker) % m_max_walkers : 0];
        for (auto it = q.begin(); it != q.end(); ++it) {
            if (it->uid == req.uid) {
                q.erase(it);
                break;
            }
        }
        m_mpw_reqs.erase(req_it);
    }

    if (walker.batch_complete()) {
        if (walker.pl == m_leaf_level) {
            m_mpw_total_leaf_batches++;
            m_mpw_total_leaf_batch_latency += (m_cur_cycle - walker.batch_start_cycle);
        }
        mpw_reset_walker(walker_id);
    }
    return true;
}

void ptw::mpw_form_and_issue_batch(unsigned walker_id) {
    wst_entry_t &walker = m_wst[walker_id];
    if (walker.status != WALKER_IDLE) return;

    bool found_seed = false;
    unsigned target_pl = 0;
    // 0401 fix: deadlock due to pl mismatch between waiting_q copy and m_mpw_reqs.
    // Previously the seed loop called mpw_resolve_initial_level() on the waiting_q
    // copy, while the batch loop called it on the m_mpw_reqs entry.  Because PWC
    // state can change between two separate lookups, the resolved pl values could
    // differ.  The seed would pick target_pl=X from the wq copy, but the batch loop
    // would resolve the same uid to pl=Y in m_mpw_reqs.  Since Y != X the entry was
    // never batched and stayed in the queue forever → deadlock.
    // Fix: always resolve against m_mpw_reqs (single source of truth) in both loops.
    auto &queue = m_split_queues[m_mpw_split ? walker_id : 0];
    for (auto &wq_entry : queue) {
        if (wq_entry.eligible_cycle > m_cur_cycle) continue;
        auto req_it = m_mpw_reqs.find(wq_entry.uid);
        if (req_it == m_mpw_reqs.end()) continue;
        mpw_req_t &req = req_it->second;
        if (req.assigned_walker != -1) continue;
        if (req.eligible_cycle > m_cur_cycle) continue;
        mpw_resolve_initial_level(req);  // resolves pl in m_mpw_reqs only
        target_pl = req.pl;
        found_seed = true;
        break;
    }
    
    if (!found_seed) return;

    unsigned batch_limit = std::max(1U, std::min(m_entries_per_walker, m_max_batch_size));
    unsigned batch_count = 0;
    unsigned long long batch_start_cycle = 0;

    walker.reset();
    walker.status = WALKER_WAITING;
    walker.pl = target_pl;

    for (auto it = queue.begin();
         it != queue.end() && batch_count < batch_limit;) {
        auto req_it = m_mpw_reqs.find(it->uid);
        if (req_it == m_mpw_reqs.end()) {
            it = queue.erase(it);
            continue;
        }

        mpw_req_t &req = req_it->second;
        if (req.assigned_walker != -1) {
            //it = queue.erase(it); // erase after the requests (or batch) entirely walk to maintain entries in the queue until completion
            continue;
        }
        if (req.eligible_cycle > m_cur_cycle) {
            ++it;
            continue;
        }

        mpw_resolve_initial_level(req);
        if (req.pl != target_pl) {
            ++it;
            continue;
        }

        req.assigned_walker = walker_id;
        if (req.queueing_counted) { // count queueing delay only if waited more than 1 cycle
            unsigned long long delay = m_cur_cycle - req.queueing_start_gpu_cycle; // measure from GPU cycle when send_walk_request was called
            m_total_queueing_delay += delay;
        }
        // 0327 removed issue_ready_cycle deferral; ICNT push happens immediately below
        walker.active_req_ids.push_back(req.uid);
        batch_start_cycle = (batch_count == 0)
            ? req.start_cycle
            : std::min(batch_start_cycle, req.start_cycle);
        batch_count++;
        it = queue.erase(it);
    }

    if (batch_count == 0) {
        walker.reset();
        return;
    }

    walker.batch_start_cycle = batch_start_cycle;
    m_mpw_total_batches++;
    m_mpw_total_batch_size += batch_count;
    if (target_pl >= m_leaf_level && target_pl <= m_pt_levels) {
        m_mpw_level_batch_count[target_pl - 1]++;
        m_mpw_level_batch_size[target_pl - 1] += batch_count;
    }
    if (m_mpw_split) {
        m_split_queue_batch_count[walker_id]++;
        m_split_queue_batch_size[walker_id] += batch_count;
    }

    // 0327 Walker step: attempt ICNT push for every entry in the new batch immediately.
    // This replaces the old issue_ready_cycle deferral mechanism.
    // If the ICNT is full, mpw_issue_request() sets pending_mf on the blocked entry;
    // issue_ready_mpw_requests() will retry those in subsequent cycles.
    //
    // IMPORTANT: do NOT break on the first ICNT failure. If we break, later entries
    // in the batch are never passed to mpw_issue_request() and therefore never get
    // pending_mf set. issue_ready_mpw_requests() only retries entries with
    // pending_mf != null, so un-tried entries are permanently stuck and the walker
    // never reaches batch_complete() → deadlock.
    // Always call mpw_issue_request() for every entry so they all get pending_mf
    // assigned when ICNT is full and can be retried next cycle.
    for (auto req_uid : walker.active_req_ids) {
        mpw_issue_request(walker_id, req_uid);
    }
}

void ptw::print_stats() const {
    printf("ptw_total_walks = %llu\n", m_total_walks);
    printf("ptw_total_level_requests = %llu\n", m_total_level_requests);
    printf("ptw_total_walk_latency = %llu\n", m_total_walk_latency);
    printf("ptw_avg_walk_latency = %.2f\n",
           m_total_walks > 0 ? (double)m_total_walk_latency / m_total_walks : 0.0);
    printf("ptw_avg_levels_per_walk = %.2f\n",
           m_total_walks > 0 ? (double)m_total_level_requests / m_total_walks : 0.0);
    printf("ptw_pwc_skipped_levels = %llu\n", m_pwc_skipped_levels);
    printf("ptw_buffer_full_stalls = %llu\n", m_buffer_full_stalls);
    printf("ptw_queued_walks = %llu\n", m_queued_walks);
    printf("ptw_total_queueing_delay = %llu\n", m_total_queueing_delay);
    printf("ptw_avg_queueing_delay = %.2f\n",
           m_queued_walks > 0 ? (double)m_total_queueing_delay / m_queued_walks : 0.0);
    unsigned long long l2_total = m_l2_hits + m_l2_misses;
    printf("ptw_l2_accesses = %llu\n", l2_total);
    printf("ptw_l2_hits = %llu\n", m_l2_hits);
    printf("ptw_l2_misses = %llu\n", m_l2_misses);
    printf("ptw_l2_hit_rate = %.4f\n", l2_total > 0 ? (double)m_l2_hits / l2_total : 0.0);
    printf("ptw_dram_requests = %llu\n", m_l2_misses);  // each L2 miss → 1 DRAM req

    if (m_mpw_enable) {
        printf("mpw_total_leaf_batches = %llu\n", m_mpw_total_leaf_batches);
        printf("mpw_avg_batch_walk_latency = %.2f\n",
               m_mpw_total_leaf_batches > 0
               ? (double)m_mpw_total_leaf_batch_latency / m_mpw_total_leaf_batches
               : 0.0);
        printf("mpw_total_batches = %llu\n", m_mpw_total_batches);
        printf("mpw_avg_batchsize = %.2f\n",
               m_mpw_total_batches > 0 ? (double)m_mpw_total_batch_size / m_mpw_total_batches : 0.0);
        // Print from root (PGD) to leaf (PTE): level m_pt_levels down to m_leaf_level
        for (unsigned l = m_pt_levels; l >= m_leaf_level; l--) {
            printf("mpw_l%u_avg_batch_size = %.2f\n", l,
                   m_mpw_level_batch_count[l - 1] > 0
                   ? (double)m_mpw_level_batch_size[l - 1] / m_mpw_level_batch_count[l - 1]
                   : 0.0);
        }
        if (m_mpw_split) {
            for (unsigned w = 0; w < m_max_walkers; w++) {
                printf("mpw_split_q%u_batches = %llu\n", w, m_split_queue_batch_count[w]);
                printf("mpw_split_q%u_avg_batch_size = %.2f\n", w,
                       m_split_queue_batch_count[w] > 0
                       ? (double)m_split_queue_batch_size[w] / m_split_queue_batch_count[w]
                       : 0.0);
            }
        }
    }
    m_pwc.print_stats();
}
