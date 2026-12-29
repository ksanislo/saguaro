#pragma once
// include/saguaro/core/pack_model_dir.hpp - where a pack's weight files are.  ds4.txt's / mm3.txt's / hy4.txt's
// model_dir names the model's folder by its absolute path (tools/ds4/pack.py, pack_gguf.py, pack_ernie55.py,
// tools/mm3/pack.py, tools/hy4/pack_gguf.py write it), so a model folder moved or copied leaves the path stale and
// the load ends with "<old path>: cannot open".  The pack sits inside the model's folder (the packers' default
// <model>/maya-ds4), so the pack's parent folder is where the moved shards are - GLM's pack already works that way:
// native_experts.txt names its shards by name and the engine looks for them beside the pack
// (include/saguaro/core/glm_pack_index.hpp:21-23).  Host code, no device: the three engine readers (src/ds4's
// ds4_model.cu's Pack::load, src/mm3/mm3_pack.hpp, src/hy4/hy4_pack.hpp) and the CPU test
// (tests/pack_model_dir_test.cpp) use it.

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

namespace maya::core {

// The pack folder's parent: "" when the pack's folder has no parent to take (a bare name, or one directly under a
// root - the shards' folder cannot sit beside it then).
inline std::string pack_parent_folder(const std::string& pack_dir) {
    std::string d = pack_dir;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    const size_t cut = d.find_last_of('/');
    if (cut == std::string::npos || cut == 0) return {};
    return d.substr(0, cut);
}

// Where a pack's file is taken from: model_dir + "/" + file where the named folder has it (a file there is taken
// as it is - a short one is the load's own to refuse, "outside its file" as mm3's and hy4's say).  Where the named
// folder has no such file, the pack's parent folder's copy by name and size: `need` bytes at least, the file's last
// tensor's end in tensors.txt - a short copy is no shard, as find_model_on_disk's whole check says (saguaro.py:2719).
// `from` (when given) gets the folder the file was taken from when the named folder lacked it, so the caller says
// one line which folder was taken.  Empty when neither holds the file: the caller's own error then names the path
// it tried first.  `file` is taken as tensors.txt lists it (a sub-folder path included); an absolute entry is the
// caller's to keep.
inline std::string pack_weights_file(const std::string& pack_dir, const std::string& model_dir,
                                     const std::string& file, uint64_t need, std::string* from) {
    std::error_code ec;
    const std::string named = model_dir + "/" + file;
    if (!model_dir.empty() && std::filesystem::is_regular_file(named, ec)) return named;
    const std::string parent = pack_parent_folder(pack_dir);
    if (parent.empty()) return {};
    const std::string p = parent + "/" + file;
    if (!std::filesystem::is_regular_file(p, ec)) return {};
    const uint64_t sz = std::filesystem::file_size(p, ec);
    if (ec || sz < need) return {};
    if (from != nullptr) *from = parent;
    return p;
}

}  // namespace maya::core