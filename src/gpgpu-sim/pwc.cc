#include "pwc.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <sstream>
#include <string>

#include "gpu-sim.h"

pwc::pwc()
    : m_gpu(nullptr),
      m_ideal(false),
      m_pt_levels(4),
      m_vpn_bits(0),
      m_leaf_level(1),
      m_requests(0) {}

pwc::~pwc() {}

void pwc::init(gpgpu_sim *gpu) {
  m_gpu = gpu;
  m_ideal = (gpu->get_config().sh_pwc_mode == 1);

  m_pt_levels = m_gpu->get_config().sh_ptw_pt_levels;
  m_vpn_bits = m_gpu->get_config().sh_ptw_vpn_bits;

  unsigned page_shift = m_gpu->get_config().sh_page_shift();
  // 0402: level 1 = leaf PTE, level m_pt_levels = root PGD.
  m_leaf_level = 1 + (page_shift - 12) / m_vpn_bits;

  unsigned level = m_pt_levels;
  std::string entry;
  std::istringstream ss(m_gpu->get_config().sh_pwc_entries);
  m_capacity.assign(m_pt_levels, 0);
  while (getline(ss, entry, ':')) {
    if (level == m_leaf_level) break;
    m_capacity[level - 1] = std::stoul(entry);
    level--;
  }
  m_capacity[m_leaf_level - 1] = 0;

  // 0402: reference-like per-level state. Index i stores level (i + 1).
  m_table.assign(m_pt_levels, std::list<new_addr_type>());
  m_ideal_table.assign(m_pt_levels, std::unordered_set<new_addr_type>());

  m_requests = 0;
  m_hits.assign(m_pt_levels, 0ULL);
  m_misses.assign(m_pt_levels, 0ULL);
  m_evictions.assign(m_pt_levels, 0ULL);

  printf("SHJ_PWC: init ideal=%d levels=%u vpn_bits=%u leaf_level=%u\n",
         m_ideal, m_pt_levels, m_vpn_bits, m_leaf_level);
}

new_addr_type pwc::get_tag(new_addr_type vpn, unsigned level) const {
  // 0402: same offset idea as reference pageWalkCache.h, generalized by
  // configurable vpn_bits and leaf_level.
  unsigned shift = m_vpn_bits * (level - m_leaf_level);
  return vpn >> shift;
}

bool pwc::probe_level(unsigned level, new_addr_type vpn, bool record_stats) {
  assert(level > m_leaf_level && level <= m_pt_levels);
  unsigned idx = level - 1;
  new_addr_type tag = get_tag(vpn, level);

  if (m_ideal) {
    bool hit = (m_ideal_table[idx].find(tag) != m_ideal_table[idx].end());
    if (record_stats) {
      if (hit) {
        m_hits[idx]++;
      } else {
        m_misses[idx]++;
      }
    }
    return hit;
  }

  if (m_capacity[idx] == 0) {
    if (record_stats) m_misses[idx]++;
    return false;
  }

  auto &level_table = m_table[idx];
  auto it = std::find(level_table.begin(), level_table.end(), tag);
  if (it == level_table.end()) {
    if (record_stats) m_misses[idx]++;
    return false;
  }

  // 0402: align with reference pageWalkCache.h.
  // A hit only checks membership and updates stats; it does NOT promote the
  // entry. The list order is updated only when finish_walk()/insert_level()
  // runs after a PTW finishes.
  if (record_stats) m_hits[idx]++;
  return true;
}

void pwc::insert_level(unsigned level, new_addr_type vpn) {
  assert(level > m_leaf_level && level <= m_pt_levels);
  unsigned idx = level - 1;
  new_addr_type tag = get_tag(vpn, level);

  if (m_ideal) {
    m_ideal_table[idx].insert(tag);
    return;
  }

  if (m_capacity[idx] == 0) return;

  auto &level_table = m_table[idx];
  auto it = std::find(level_table.begin(), level_table.end(), tag);
  if (it != level_table.end()) {
    level_table.erase(it);
    level_table.push_front(tag);
    return;
  }

  if (level_table.size() >= m_capacity[idx]) {
    level_table.pop_back();
    m_evictions[idx]++;
  }
  level_table.push_front(tag);
}

unsigned pwc::resolve_next_level(new_addr_type vpn, unsigned max_level,
                                 unsigned *num_skipped) {
  assert(max_level >= m_leaf_level && max_level <= m_pt_levels);

  unsigned current_level = max_level;
  unsigned skipped = 0;

  for (unsigned level = max_level; level > m_leaf_level; level--) {
    if (probe_level(level, vpn, true)) {
      current_level = level - 1;
      skipped++;
      continue;
    }
    current_level = level;
    break;
  }

  if (num_skipped) *num_skipped = skipped;
  m_requests++;
  return current_level;
}

void pwc::finish_walk(new_addr_type vpn, unsigned walked_level) {
  assert(walked_level >= m_leaf_level && walked_level <= m_pt_levels);

  if (walked_level == m_leaf_level) return;

  if (m_ideal) {
    // Oracle: insert all cacheable levels simultaneously on first completion so
    // that any subsequent request hits at L2 (leaf+1), not just the walked level.
    // Redundant calls from later level completions are harmless (set insert).
    for (unsigned l = m_leaf_level + 1; l <= m_pt_levels; l++)
      insert_level(l, vpn);
    return;
  }

  insert_level(walked_level, vpn);
}

void pwc::invalidate_all() {
  for (auto &level_table : m_table) level_table.clear();
  for (auto &level_table : m_ideal_table) level_table.clear();
}

void pwc::print_stats() const {
  printf("\n==== SHJ_PWC_STATS (ideal=%d) ====\n", m_ideal);

  unsigned long long total_hits = 0;
  unsigned long long total_misses = 0;
  unsigned long long total_evictions = 0;

  for (int level = static_cast<int>(m_pt_levels);
       level >= static_cast<int>(m_leaf_level); level--) {
    unsigned idx = static_cast<unsigned>(level - 1);
    unsigned long long accesses = m_hits[idx] + m_misses[idx];
    double hit_rate = accesses > 0 ? 100.0 * m_hits[idx] / accesses : 0.0;
    printf("L%-2u Accesses %8llu  Hits %8llu  Misses %8llu"
           "  HitRate %6.2f%%  Evictions %llu\n",
           level, accesses, m_hits[idx], m_misses[idx], hit_rate,
           m_evictions[idx]);
    total_hits += m_hits[idx];
    total_misses += m_misses[idx];
    total_evictions += m_evictions[idx];
  }

  unsigned long long total_accesses = total_hits + total_misses;
  double total_hit_rate =
      total_accesses > 0 ? 100.0 * total_hits / total_accesses : 0.0;
  double avg_hits_per_req =
      m_requests > 0 ? (double)total_hits / m_requests : 0.0;
  // Each request always needs to fetch the leaf PTE; cacheable levels above
  // that can be skipped on a hit. avg_mem_reqs = total_levels - avg_hits.
  double avg_mem_reqs = m_pt_levels - avg_hits_per_req;

  printf("Tot Accesses %8llu  Hits %8llu  Misses %8llu"
         "  HitRate %6.2f%%  Evictions %llu\n",
         total_accesses, total_hits, total_misses, total_hit_rate,
         total_evictions);
  printf("PWC Requests %8llu  avgHitsPerReq %6.3f  avgMemReqsPerWalk %6.3f\n",
         m_requests, avg_hits_per_req, avg_mem_reqs);
  printf("==== SHJ_PWC_STATS end ====\n\n");
}
