// Uses the exact upstream tokenizer implementation; no alternate vocabulary algorithm.
#include "utils/trie.h"
#include <iostream>
#include <string>

static inline int hex_nibble(unsigned char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  OptimizedTrieTokenizer tokenizer(argv[1]);
  if (!tokenizer.inited()) return 3;
  std::string hex, input, out;
  while (std::getline(std::cin, hex)) {
    if (hex.size() % 2) return 4;
    input.clear();
    input.reserve(hex.size() / 2);
    for (size_t i = 0; i < hex.size(); i += 2) {
      int hi = hex_nibble(static_cast<unsigned char>(hex[i]));
      int lo = hex_nibble(static_cast<unsigned char>(hex[i + 1]));
      if (hi < 0 || lo < 0) return 4;
      input.push_back(static_cast<char>((hi << 4) | lo));
    }
    auto ids = tokenizer.encode(input);
    if (tokenizer.decode(ids) != input) return 5;
    out.clear();
    out.reserve(ids.size() * 6 + 3);
    out.push_back('[');
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i) out.push_back(',');
      out.append(std::to_string(ids[i]));
    }
    out.append("]\n");
    std::cout.write(out.data(), static_cast<std::streamsize>(out.size()));
    std::cout.flush();
  }
}
