#include "tlb_mshr.h"
#include <cassert>

tlb_mshr::tlb_mshr(unsigned max_entries)
    : m_max_entries(max_entries) {}

bool tlb_mshr::probe(new_addr_type vpn) const {
    return m_entries.find(vpn) != m_entries.end();
}

bool tlb_mshr::full() const {
    return m_entries.size() >= m_max_entries;
}

void tlb_mshr::add(new_addr_type vpn) {
    assert(!full());
    m_entries.insert(vpn);
}

void tlb_mshr::remove(new_addr_type vpn) {
    m_entries.erase(vpn);
}
