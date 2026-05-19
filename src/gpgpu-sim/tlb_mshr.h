#ifndef TLB_MSHR_H
#define TLB_MSHR_H

#include <set>
#include "gpu-cache.h"  // for new_addr_type

class tlb_mshr {
public:
    tlb_mshr(unsigned max_entries);

    // Check if vpn is already pending (being walked by PTW)
    bool probe(new_addr_type vpn) const;

    // Check if MSHR is full (no room for a new vpn)
    bool full() const;

    // Register a new pending vpn
    void add(new_addr_type vpn);

    // Remove vpn on fill completion
    void remove(new_addr_type vpn);

    // Current number of entries
    unsigned size() const { return m_entries.size(); }
    unsigned max_size() const { return m_max_entries; }

private:
    std::set<new_addr_type> m_entries;  // set of pending VPNs
    unsigned m_max_entries;
};

#endif
