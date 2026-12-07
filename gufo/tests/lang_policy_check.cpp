// Exhaustive equivalence check of gufo's LanguagePolicy (the port) against
// this repository's native/qwen4_policy.hpp (the original) on a real
// vocabulary:
//
//   g++ -O2 -std=c++20 -I GUFO -I REPO/native gufo/tests/lang_policy_check.cpp \
//       GUFO/src/runtime/sampling/lang_policy.cpp -o lang_policy_check
//   ./lang_policy_check vocab.bin classes.bin ko
//
// vocab.bin and classes.bin come from dump_gguf_vocab.py. Every token is
// checked in every DFA state; the transition tables must match row by row.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "qwen4_policy.hpp"
#include "src/runtime/sampling/lang_policy.hpp"

namespace {

struct Vocab {
  std::vector<std::string> pieces;
  std::vector<std::uint8_t> types;
};

Vocab ReadVocab(const char* path) {
  std::ifstream f(path, std::ios::binary);
  std::uint32_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 4);
  Vocab v;
  v.pieces.resize(n);
  v.types.resize(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    std::uint8_t ty = 0;
    std::uint32_t len = 0;
    f.read(reinterpret_cast<char*>(&ty), 1);
    f.read(reinterpret_cast<char*>(&len), 4);
    v.pieces[i].resize(len);
    f.read(v.pieces[i].data(), len);
    v.types[i] = ty;
  }
  if (!f)
    throw std::runtime_error("truncated vocab file");
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s vocab.bin classes.bin profile\n", argv[0]);
    return 2;
  }
  const auto vocab = ReadVocab(argv[1]);
  std::vector<std::uint8_t> cls(0x110000);
  {
    std::ifstream f(argv[2], std::ios::binary);
    f.read(reinterpret_cast<char*>(cls.data()), cls.size());
    if (!f)
      throw std::runtime_error("truncated classes file");
  }
  const auto V = static_cast<std::uint32_t>(vocab.pieces.size());

  const auto t0 = std::chrono::steady_clock::now();
  const auto port = gufo::sampling::LanguagePolicy::Compile(
      argv[3], V, [&](std::uint32_t t) { return vocab.pieces[t]; });
  const auto t1 = std::chrono::steady_clock::now();

  // The original: every non-empty token as a normal token (gufo writes
  // special tokens as their literal ASCII text), one stop token as EOS.
  std::vector<std::uint32_t> offs(V + 1, 0);
  std::string bytes;
  std::vector<std::uint8_t> types(V, 1);
  std::uint32_t eos = V;
  for (std::uint32_t t = 0; t < V; ++t) {
    bytes += vocab.pieces[t];
    offs[t + 1] = static_cast<std::uint32_t>(bytes.size());
    if (vocab.pieces[t] == "<|im_end|>")
      eos = t;
  }
  if (eos == V)
    throw std::runtime_error("no <|im_end|> token");
  types[eos] = 3;
  std::uint16_t nr = static_cast<std::uint16_t>(port->root_count());
  const auto dfa = qwen4::policy::ByteDfa::build(cls.data(), nr);
  const auto orig = qwen4::policy::CompiledPolicy::compile(
      dfa, V, offs.data(), reinterpret_cast<const std::uint8_t*>(bytes.data()),
      types.data(), &eos, 1);
  const auto t2 = std::chrono::steady_clock::now();

  std::size_t mismatches = 0;
  if (orig.dfa.num_states != port->state_count()) {
    std::printf("state count differs: original %u port %zu\n",
                orig.dfa.num_states, port->state_count());
    return 1;
  }
  const std::uint32_t rem = 1U << 20;
  std::size_t allowed_root[4] = {};
  std::size_t mid_allowed = 0;
  for (std::uint32_t s = 0; s < orig.dfa.num_states; ++s) {
    const auto st = static_cast<std::uint16_t>(s);
    for (std::uint32_t t = 0; t < V; ++t) {
      const bool a = orig.is_allowed(st, t, rem);
      const bool b = port->Allows(st, t);
      if (s < nr)
        allowed_root[s] += b;
      else
        mid_allowed += b;
      if (a != b && mismatches++ < 20)
        std::printf("mismatch state=%u token=%u original=%d port=%d\n", s, t,
                    a, b);
      if (a && b && t != eos) {  // EOS: the original keeps the root
        const auto na = orig.advance_token(st, t);
        const auto nb = port->Advance(st, t);
        if (na != nb && mismatches++ < 20)
          std::printf("advance mismatch state=%u token=%u %u vs %u\n", s, t,
                      na, nb);
      }
    }
  }
  const std::chrono::duration<double, std::milli> port_ms = t1 - t0;
  const std::chrono::duration<double, std::milli> orig_ms = t2 - t1;
  std::printf(
      "profile=%s vocab=%u roots=%u states=%zu port_compile_ms=%.1f "
      "original_compile_ms=%.1f resident_kib=%zu\n",
      argv[3], V, nr, port->state_count(), port_ms.count(), orig_ms.count(),
      port->ResidentBytes() / 1024);
  for (std::uint32_t r = 0; r < nr; ++r)
    std::printf("root %u allows %zu tokens (%.2f%%)\n", r, allowed_root[r],
                100.0 * double(allowed_root[r]) / V);
  std::printf("partial-character states allow %zu token transitions\n",
              mid_allowed);
  std::printf("checked %zu (state, token) pairs: %zu mismatches\n",
              std::size_t(orig.dfa.num_states) * V, mismatches);
  return mismatches == 0 ? 0 : 1;
}
