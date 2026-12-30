// runtime/mem/include/saguaro/mem/giveback_refusals.hpp - the give-backs a memory seat was refused
// (hip_chat_ram-145 step 2): the bytes a chat's seat asked to give back and the driver or the OS would not
// (a refused unregister leaves the piece registered, a refused MADV_DONTNEED leaves the pages populated -
// both really still held).  One figure for the process: the seat that refuses notes it and a retry that
// lands takes it back (runtime/mem/src/part_memory_device.cpp), and the host's RAM ledger names it instead
// of letting it fall into "other" (app/model_host/host_ram.hpp's line).  Lock-free: one atomic, read beside
// the ledger's own figures.
#pragma once

#include <atomic>
#include <cstdint>

namespace saguaro::mem {

/// The bytes of refused give-backs the process still holds (a retry that landed is taken back).
inline std::atomic<uint64_t>& refused_giveback_bytes() {
    static std::atomic<uint64_t> n{0};
    return n;
}

}  // namespace saguaro::mem
