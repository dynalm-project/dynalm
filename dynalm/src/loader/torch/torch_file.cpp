#include "loader/torch/torch_file.h"

#include <cstring>
#include <string_view>
#include <unordered_map>
#include <variant>

#include "dynacore/tensor/fp16.h"

namespace dynalm {

int64_t TorchTensor::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

namespace {

// ---- zip ------------------------------------------------------------------

struct ZipEntry {
  uint64_t offset = 0;  // of the data
  uint64_t size = 0;
};

uint16_t rd16(const std::byte* p) { return static_cast<uint16_t>(std::to_integer<uint16_t>(p[0]) | std::to_integer<uint16_t>(p[1]) << 8); }
uint32_t rd32(const std::byte* p) { return rd16(p) | static_cast<uint32_t>(rd16(p + 2)) << 16; }
uint64_t rd64(const std::byte* p) { return rd32(p) | static_cast<uint64_t>(rd32(p + 4)) << 32; }

Result<std::unordered_map<std::string, ZipEntry>> read_zip(const MappedFile& f) {
  const std::byte* b = f.data();
  const size_t n = f.size();
  if (n < 22) return Corrupt("torch file: too small for a zip archive");
  // End of central directory: the last 22 bytes plus a comment of up to 64 KiB.
  size_t eocd = n;
  for (size_t i = n - 22 + 1; i-- > (n > 22 + 65535 ? n - 22 - 65535 : 0);) {
    if (rd32(b + i) == 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd == n) return Corrupt("torch file: not a zip archive (no end of central directory)");
  uint64_t count = rd16(b + eocd + 10), cd_size = rd32(b + eocd + 12), cd_off = rd32(b + eocd + 16);
  if ((count == 0xFFFF || cd_off == 0xFFFFFFFF) && eocd >= 20 && rd32(b + eocd - 20) == 0x07064b50) {
    const uint64_t z64 = rd64(b + eocd - 20 + 8);
    if (z64 + 56 > n || rd32(b + z64) != 0x06064b50) return Corrupt("torch file: bad zip64 end record");
    count = rd64(b + z64 + 32);
    cd_size = rd64(b + z64 + 40);
    cd_off = rd64(b + z64 + 48);
  }
  if (cd_off > n || cd_size > n - cd_off) return Corrupt("torch file: central directory out of range");
  std::unordered_map<std::string, ZipEntry> out;
  uint64_t p = cd_off;
  for (uint64_t e = 0; e < count; ++e) {
    if (p + 46 > n || rd32(b + p) != 0x02014b50) return Corrupt("torch file: bad central directory entry");
    const uint16_t method = rd16(b + p + 10);
    uint64_t csize = rd32(b + p + 20), usize = rd32(b + p + 24), loff = rd32(b + p + 42);
    const uint16_t name_len = rd16(b + p + 28), extra_len = rd16(b + p + 30), comment_len = rd16(b + p + 32);
    if (p + 46 + name_len + extra_len + comment_len > n) return Corrupt("torch file: central directory entry out of range");
    std::string name(reinterpret_cast<const char*>(b + p + 46), name_len);
    // zip64 extra field: the 0xFFFFFFFF fields, in order usize, csize, offset.
    for (uint64_t x = p + 46 + name_len; x + 4 <= p + 46 + name_len + extra_len;) {
      const uint16_t id = rd16(b + x), len = rd16(b + x + 2);
      if (id == 0x0001) {
        uint64_t q = x + 4;
        if (usize == 0xFFFFFFFF && q + 8 <= x + 4 + len) usize = rd64(b + q), q += 8;
        if (csize == 0xFFFFFFFF && q + 8 <= x + 4 + len) csize = rd64(b + q), q += 8;
        if (loff == 0xFFFFFFFF && q + 8 <= x + 4 + len) loff = rd64(b + q);
      }
      x += 4 + len;
    }
    if (method != 0 || csize != usize) return Unsupported("torch file: compressed zip entry " + name);
    if (loff + 30 > n || rd32(b + loff) != 0x04034b50) return Corrupt("torch file: bad local header for " + name);
    const uint64_t data = loff + 30 + rd16(b + loff + 26) + rd16(b + loff + 28);
    if (data > n || usize > n - data) return Corrupt("torch file: entry out of range: " + name);
    out[name] = {data, usize};
    p += 46 + name_len + extra_len + comment_len;
  }
  return out;
}

// ---- pickle ---------------------------------------------------------------

struct Object;
using ObjectPtr = std::shared_ptr<Object>;

struct Global {
  std::string module, name;
};
struct Storage {
  std::string key;
  int dtype = 0;  // 0 f32, 1 f16, 2 bf16
};
struct Tensor {
  std::shared_ptr<Storage> storage;
  int64_t offset = 0;
  std::vector<int64_t> shape, stride;
};
struct Mark {};

struct Object {
  using List = std::vector<ObjectPtr>;
  using Dict = std::vector<std::pair<ObjectPtr, ObjectPtr>>;
  // Tuples and lists share List; the tag tells them apart only where it matters.
  std::variant<std::monostate, bool, int64_t, double, std::string, List, Dict, Global, std::shared_ptr<Storage>, Tensor, Mark>
      v;
};

ObjectPtr make(auto&& value) {
  auto o = std::make_shared<Object>();
  o->v = std::forward<decltype(value)>(value);
  return o;
}

Result<int64_t> as_int(const ObjectPtr& o) {
  if (const auto* i = std::get_if<int64_t>(&o->v)) return *i;
  if (const auto* b = std::get_if<bool>(&o->v)) return static_cast<int64_t>(*b);
  return Corrupt("torch file: expected an int in the pickle");
}

Result<std::vector<int64_t>> as_ints(const ObjectPtr& o) {
  const auto* l = std::get_if<Object::List>(&o->v);
  if (l == nullptr) return Corrupt("torch file: expected a tuple of ints");
  std::vector<int64_t> out;
  for (const ObjectPtr& e : *l) {
    ENGINE_ASSIGN_OR_RETURN(int64_t i, as_int(e));
    out.push_back(i);
  }
  return out;
}

class Unpickler {
 public:
  explicit Unpickler(std::string_view data) : d_(data) {}

  Result<ObjectPtr> run() {
    while (p_ < d_.size()) {
      const auto op = static_cast<uint8_t>(d_[p_++]);
      switch (op) {
        case 0x80: ENGINE_RETURN_IF_ERROR(need(1)); ++p_; break;   // PROTO
        case 0x95: ENGINE_RETURN_IF_ERROR(need(8)); p_ += 8; break;  // FRAME
        case '.':                                                     // STOP
          if (stack_.empty()) return Corrupt("torch file: empty pickle");
          return stack_.back();
        case '(': stack_.push_back(make(Mark{})); break;
        case ')': stack_.push_back(make(Object::List{})); break;
        case ']': stack_.push_back(make(Object::List{})); break;
        case '}': stack_.push_back(make(Object::Dict{})); break;
        case 'N': stack_.push_back(make(std::monostate{})); break;
        case 0x88: stack_.push_back(make(true)); break;
        case 0x89: stack_.push_back(make(false)); break;
        case 'K': { ENGINE_ASSIGN_OR_RETURN(uint64_t v, uint_le(1)); stack_.push_back(make(static_cast<int64_t>(v))); break; }
        case 'M': { ENGINE_ASSIGN_OR_RETURN(uint64_t v, uint_le(2)); stack_.push_back(make(static_cast<int64_t>(v))); break; }
        case 'J': {
          ENGINE_ASSIGN_OR_RETURN(uint64_t v, uint_le(4));
          stack_.push_back(make(static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(v)))));
          break;
        }
        case 0x8a: {  // LONG1
          ENGINE_ASSIGN_OR_RETURN(uint64_t len, uint_le(1));
          if (len > 8) return Unsupported("torch file: integer longer than 8 bytes");
          ENGINE_RETURN_IF_ERROR(need(len));
          int64_t v = 0;
          for (uint64_t i = 0; i < len; ++i) v |= static_cast<int64_t>(static_cast<uint8_t>(d_[p_ + i])) << (8 * i);
          if (len > 0 && len < 8 && (static_cast<uint8_t>(d_[p_ + len - 1]) & 0x80)) v -= int64_t{1} << (8 * len);
          p_ += len;
          stack_.push_back(make(v));
          break;
        }
        case 'G': {  // BINFLOAT, big-endian
          ENGINE_RETURN_IF_ERROR(need(8));
          uint64_t bits = 0;
          for (int i = 0; i < 8; ++i) bits = bits << 8 | static_cast<uint8_t>(d_[p_ + i]);
          p_ += 8;
          double v;
          std::memcpy(&v, &bits, 8);
          stack_.push_back(make(v));
          break;
        }
        case 'X': { ENGINE_ASSIGN_OR_RETURN(uint64_t n, uint_le(4)); ENGINE_RETURN_IF_ERROR(push_str(n)); break; }
        case 0x8c: { ENGINE_ASSIGN_OR_RETURN(uint64_t n, uint_le(1)); ENGINE_RETURN_IF_ERROR(push_str(n)); break; }
        case 0x8d: { ENGINE_ASSIGN_OR_RETURN(uint64_t n, uint_le(8)); ENGINE_RETURN_IF_ERROR(push_str(n)); break; }
        case 'U': { ENGINE_ASSIGN_OR_RETURN(uint64_t n, uint_le(1)); ENGINE_RETURN_IF_ERROR(push_str(n)); break; }  // SHORT_BINSTRING
        case 'T': { ENGINE_ASSIGN_OR_RETURN(uint64_t n, uint_le(4)); ENGINE_RETURN_IF_ERROR(push_str(n)); break; }  // BINSTRING
        case 'q': { ENGINE_ASSIGN_OR_RETURN(uint64_t i, uint_le(1)); ENGINE_RETURN_IF_ERROR(put(i)); break; }
        case 'r': { ENGINE_ASSIGN_OR_RETURN(uint64_t i, uint_le(4)); ENGINE_RETURN_IF_ERROR(put(i)); break; }
        case 0x94: ENGINE_RETURN_IF_ERROR(put(memo_.size())); break;  // MEMOIZE
        case 'h': { ENGINE_ASSIGN_OR_RETURN(uint64_t i, uint_le(1)); ENGINE_RETURN_IF_ERROR(get(i)); break; }
        case 'j': { ENGINE_ASSIGN_OR_RETURN(uint64_t i, uint_le(4)); ENGINE_RETURN_IF_ERROR(get(i)); break; }
        case 0x85: ENGINE_RETURN_IF_ERROR(tuple_n(1)); break;
        case 0x86: ENGINE_RETURN_IF_ERROR(tuple_n(2)); break;
        case 0x87: ENGINE_RETURN_IF_ERROR(tuple_n(3)); break;
        case 't': {  // TUPLE
          ENGINE_ASSIGN_OR_RETURN(Object::List items, pop_mark());
          stack_.push_back(make(std::move(items)));
          break;
        }
        case 'l': {  // LIST
          ENGINE_ASSIGN_OR_RETURN(Object::List items, pop_mark());
          stack_.push_back(make(std::move(items)));
          break;
        }
        case 'a': {  // APPEND
          if (stack_.size() < 2) return Corrupt("torch file: APPEND on a short stack");
          ObjectPtr v = stack_.back();
          stack_.pop_back();
          auto* l = std::get_if<Object::List>(&stack_.back()->v);
          if (l == nullptr) return Corrupt("torch file: APPEND to a non-list");
          l->push_back(std::move(v));
          break;
        }
        case 'e': {  // APPENDS
          ENGINE_ASSIGN_OR_RETURN(Object::List items, pop_mark());
          if (stack_.empty()) return Corrupt("torch file: APPENDS on an empty stack");
          auto* l = std::get_if<Object::List>(&stack_.back()->v);
          if (l == nullptr) return Corrupt("torch file: APPENDS to a non-list");
          for (ObjectPtr& i : items) l->push_back(std::move(i));
          break;
        }
        case 's': {  // SETITEM
          if (stack_.size() < 3) return Corrupt("torch file: SETITEM on a short stack");
          ObjectPtr v = stack_.back();
          stack_.pop_back();
          ObjectPtr k = stack_.back();
          stack_.pop_back();
          auto* dct = std::get_if<Object::Dict>(&stack_.back()->v);
          if (dct == nullptr) return Corrupt("torch file: SETITEM on a non-dict");
          dct->emplace_back(std::move(k), std::move(v));
          break;
        }
        case 'u': {  // SETITEMS
          ENGINE_ASSIGN_OR_RETURN(Object::List items, pop_mark());
          if (stack_.empty() || items.size() % 2 != 0) return Corrupt("torch file: bad SETITEMS");
          auto* dct = std::get_if<Object::Dict>(&stack_.back()->v);
          if (dct == nullptr) return Corrupt("torch file: SETITEMS on a non-dict");
          for (size_t i = 0; i < items.size(); i += 2) dct->emplace_back(items[i], items[i + 1]);
          break;
        }
        case 'c': {  // GLOBAL "module\nname\n"
          ENGINE_ASSIGN_OR_RETURN(std::string module, line());
          ENGINE_ASSIGN_OR_RETURN(std::string name, line());
          ENGINE_RETURN_IF_ERROR(check_global(module, name));
          stack_.push_back(make(Global{std::move(module), std::move(name)}));
          break;
        }
        case 0x93: {  // STACK_GLOBAL
          if (stack_.size() < 2) return Corrupt("torch file: STACK_GLOBAL on a short stack");
          auto* name = std::get_if<std::string>(&stack_.back()->v);
          auto* module = std::get_if<std::string>(&stack_[stack_.size() - 2]->v);
          if (name == nullptr || module == nullptr) return Corrupt("torch file: bad STACK_GLOBAL");
          Global g{*module, *name};
          stack_.resize(stack_.size() - 2);
          ENGINE_RETURN_IF_ERROR(check_global(g.module, g.name));
          stack_.push_back(make(std::move(g)));
          break;
        }
        case 'Q': {  // BINPERSID: ('storage', storage type, key, location, numel)
          if (stack_.empty()) return Corrupt("torch file: BINPERSID on an empty stack");
          ObjectPtr pid = stack_.back();
          stack_.pop_back();
          ENGINE_ASSIGN_OR_RETURN(ObjectPtr s, storage(pid));
          stack_.push_back(std::move(s));
          break;
        }
        case 'R': {  // REDUCE
          if (stack_.size() < 2) return Corrupt("torch file: REDUCE on a short stack");
          ObjectPtr args = stack_.back();
          stack_.pop_back();
          ObjectPtr fn = stack_.back();
          stack_.pop_back();
          ENGINE_ASSIGN_OR_RETURN(ObjectPtr r, reduce(fn, args));
          stack_.push_back(std::move(r));
          break;
        }
        case 'b':  // BUILD: state for an object (OrderedDict metadata); dropped
          if (stack_.size() < 2) return Corrupt("torch file: BUILD on a short stack");
          stack_.pop_back();
          break;
        default:
          return Unsupported("torch file: pickle opcode 0x" + hex(op) + " is not supported");
      }
    }
    return Corrupt("torch file: pickle without STOP");
  }

 private:
  static std::string hex(uint8_t v) {
    const char* h = "0123456789abcdef";
    return {h[v >> 4], h[v & 15]};
  }
  Status need(uint64_t n) const {
    return n <= d_.size() - p_ ? Status::Ok() : Corrupt("torch file: truncated pickle");
  }
  Result<uint64_t> uint_le(int n) {
    ENGINE_RETURN_IF_ERROR(need(static_cast<uint64_t>(n)));
    uint64_t v = 0;
    for (int i = 0; i < n; ++i) v |= static_cast<uint64_t>(static_cast<uint8_t>(d_[p_ + i])) << (8 * i);
    p_ += static_cast<size_t>(n);
    return v;
  }
  Status push_str(uint64_t n) {
    ENGINE_RETURN_IF_ERROR(need(n));
    stack_.push_back(make(std::string(d_.substr(p_, n))));
    p_ += n;
    return Status::Ok();
  }
  Result<std::string> line() {
    const size_t e = d_.find('\n', p_);
    if (e == std::string_view::npos) return Corrupt("torch file: unterminated GLOBAL");
    std::string s(d_.substr(p_, e - p_));
    p_ = e + 1;
    return s;
  }
  Status put(uint64_t i) {
    if (stack_.empty()) return Corrupt("torch file: memo put on an empty stack");
    if (i > (1u << 24)) return Corrupt("torch file: memo index too large");
    if (memo_.size() <= i) memo_.resize(i + 1);
    memo_[i] = stack_.back();
    return Status::Ok();
  }
  Status get(uint64_t i) {
    if (i >= memo_.size() || memo_[i] == nullptr) return Corrupt("torch file: memo get of an unset slot");
    stack_.push_back(memo_[i]);
    return Status::Ok();
  }
  Status tuple_n(size_t n) {
    if (stack_.size() < n) return Corrupt("torch file: tuple on a short stack");
    Object::List items(stack_.end() - static_cast<ptrdiff_t>(n), stack_.end());
    stack_.resize(stack_.size() - n);
    stack_.push_back(make(std::move(items)));
    return Status::Ok();
  }
  Result<Object::List> pop_mark() {
    for (size_t i = stack_.size(); i-- > 0;) {
      if (std::holds_alternative<Mark>(stack_[i]->v)) {
        Object::List items(stack_.begin() + static_cast<ptrdiff_t>(i) + 1, stack_.end());
        stack_.resize(i);
        return items;
      }
    }
    return Corrupt("torch file: no MARK on the stack");
  }
  static Status check_global(const std::string& module, const std::string& name) {
    static const std::pair<const char*, const char*> kAllowed[] = {
        {"torch._utils", "_rebuild_tensor_v2"}, {"torch._utils", "_rebuild_parameter"},
        {"collections", "OrderedDict"},         {"torch", "FloatStorage"},
        {"torch", "HalfStorage"},               {"torch", "BFloat16Storage"},
        {"torch", "float32"},                   {"torch", "float16"},
        {"torch", "bfloat16"}};
    for (const auto& [m, n] : kAllowed) {
      if (module == m && name == n) return Status::Ok();
    }
    return Unsupported("torch file: refusing global " + module + "." + name);
  }
  Result<ObjectPtr> storage(const ObjectPtr& pid) {
    const auto* t = std::get_if<Object::List>(&pid->v);
    if (t == nullptr || t->size() < 3) return Corrupt("torch file: bad persistent id");
    const auto* tag = std::get_if<std::string>(&(*t)[0]->v);
    const auto* type = std::get_if<Global>(&(*t)[1]->v);
    const auto* key = std::get_if<std::string>(&(*t)[2]->v);
    if (tag == nullptr || *tag != "storage" || type == nullptr || key == nullptr) {
      return Corrupt("torch file: bad persistent id");
    }
    auto s = std::make_shared<Storage>();
    s->key = *key;
    if (type->name == "FloatStorage" || type->name == "float32") {
      s->dtype = 0;
    } else if (type->name == "HalfStorage" || type->name == "float16") {
      s->dtype = 1;
    } else if (type->name == "BFloat16Storage" || type->name == "bfloat16") {
      s->dtype = 2;
    } else {
      return Unsupported("torch file: storage type " + type->name);
    }
    return make(std::move(s));
  }
  Result<ObjectPtr> reduce(const ObjectPtr& fn, const ObjectPtr& args) {
    const auto* g = std::get_if<Global>(&fn->v);
    const auto* a = std::get_if<Object::List>(&args->v);
    if (g == nullptr || a == nullptr) return Corrupt("torch file: REDUCE of a non-callable");
    if (g->name == "OrderedDict") return make(Object::Dict{});
    if (g->name == "_rebuild_parameter") {
      if (a->empty() || !std::holds_alternative<Tensor>((*a)[0]->v)) return Corrupt("torch file: bad _rebuild_parameter");
      return (*a)[0];
    }
    if (g->name == "_rebuild_tensor_v2") {
      if (a->size() < 4) return Corrupt("torch file: bad _rebuild_tensor_v2");
      const auto* s = std::get_if<std::shared_ptr<Storage>>(&(*a)[0]->v);
      if (s == nullptr) return Corrupt("torch file: _rebuild_tensor_v2 without a storage");
      Tensor t;
      t.storage = *s;
      ENGINE_ASSIGN_OR_RETURN(t.offset, as_int((*a)[1]));
      ENGINE_ASSIGN_OR_RETURN(t.shape, as_ints((*a)[2]));
      ENGINE_ASSIGN_OR_RETURN(t.stride, as_ints((*a)[3]));
      if (t.shape.size() != t.stride.size()) return Corrupt("torch file: shape and stride ranks differ");
      return make(std::move(t));
    }
    return Unsupported("torch file: cannot call " + g->module + "." + g->name);
  }

  std::string_view d_;
  size_t p_ = 0;
  std::vector<ObjectPtr> stack_;
  std::vector<ObjectPtr> memo_;
};

Status materialize(const Tensor& t, const MappedFile& f, const std::unordered_map<std::string, ZipEntry>& zip,
                   const std::string& prefix, TorchTensor& out) {
  auto it = zip.find(prefix + "data/" + t.storage->key);
  if (it == zip.end()) return Corrupt("torch file: missing storage " + t.storage->key);
  const size_t esize = t.storage->dtype == 0 ? 4 : 2;
  const uint64_t elems = it->second.size / esize;
  out.shape = t.shape;
  const int64_t n = out.numel();
  // The largest element offset the view reaches.
  int64_t last = t.offset;
  bool contiguous = true;
  int64_t expect = 1;
  for (size_t d = t.shape.size(); d-- > 0;) {
    if (t.shape[d] < 0 || t.stride[d] < 0) return Corrupt("torch file: negative shape or stride");
    if (t.shape[d] == 0) {
      out.data = nullptr;
      return Status::Ok();
    }
    last += (t.shape[d] - 1) * t.stride[d];
    if (t.shape[d] != 1 && t.stride[d] != expect) contiguous = false;
    expect *= t.shape[d];
  }
  if (t.offset < 0 || static_cast<uint64_t>(last) >= elems) return Corrupt("torch file: tensor outside its storage");
  const std::byte* base = f.data() + it->second.offset;
  if (t.storage->dtype == 0 && contiguous && reinterpret_cast<uintptr_t>(base) % alignof(float) == 0) {
    out.data = reinterpret_cast<const float*>(base) + t.offset;
    return Status::Ok();
  }
  out.owned.resize(static_cast<size_t>(n));
  std::vector<int64_t> idx(t.shape.size(), 0);
  for (int64_t i = 0; i < n; ++i) {
    int64_t off = t.offset;
    for (size_t d = 0; d < idx.size(); ++d) off += idx[d] * t.stride[d];
    float v;
    if (t.storage->dtype == 0) {
      std::memcpy(&v, base + off * 4, 4);
    } else {
      uint16_t h;
      std::memcpy(&h, base + off * 2, 2);
      v = t.storage->dtype == 1 ? fp16_to_fp32(h) : bf16_to_fp32(h);
    }
    out.owned[static_cast<size_t>(i)] = v;
    for (size_t d = idx.size(); d-- > 0;) {
      if (++idx[d] < t.shape[d]) break;
      idx[d] = 0;
    }
  }
  out.data = out.owned.data();
  return Status::Ok();
}

Status flatten(const ObjectPtr& o, const std::string& name, const MappedFile& f,
               const std::unordered_map<std::string, ZipEntry>& zip, const std::string& prefix, TorchFile& out) {
  if (const auto* t = std::get_if<Tensor>(&o->v)) {
    TorchTensor tt;
    ENGINE_RETURN_IF_ERROR(materialize(*t, f, zip, prefix, tt));
    out.tensors[name] = std::move(tt);
    return Status::Ok();
  }
  if (const auto* d = std::get_if<Object::Dict>(&o->v)) {
    for (const auto& [k, v] : *d) {
      std::string key;
      if (const auto* s = std::get_if<std::string>(&k->v)) {
        key = *s;
      } else if (const auto* i = std::get_if<int64_t>(&k->v)) {
        key = std::to_string(*i);
      } else {
        continue;
      }
      ENGINE_RETURN_IF_ERROR(flatten(v, name.empty() ? key : name + "." + key, f, zip, prefix, out));
    }
  }
  return Status::Ok();  // other values (versions, metadata) carry no tensors
}

}  // namespace

Result<TorchFile> read_torch_file(const std::string& path) {
  TorchFile out;
  ENGINE_ASSIGN_OR_RETURN(out.file, MappedFile::open(path));
  ENGINE_ASSIGN_OR_RETURN(auto zip, read_zip(*out.file));
  std::string pkl;
  for (const auto& [name, e] : zip) {
    if (name.size() >= 8 && name.compare(name.size() - 8, 8, "data.pkl") == 0 &&
        name.find('/') == name.size() - 9) {
      pkl = name;
      break;
    }
  }
  if (pkl.empty()) return Corrupt("torch file: no data.pkl in " + path);
  const std::string prefix = pkl.substr(0, pkl.size() - 8);  // "archive/"
  if (auto bo = zip.find(prefix + "byteorder"); bo != zip.end()) {
    const std::string_view v(reinterpret_cast<const char*>(out.file->data() + bo->second.offset), bo->second.size);
    if (v != "little") return Unsupported("torch file: byte order " + std::string(v));
  }
  const ZipEntry& e = zip[pkl];
  Unpickler u(std::string_view(reinterpret_cast<const char*>(out.file->data() + e.offset), e.size));
  ENGINE_ASSIGN_OR_RETURN(ObjectPtr root, u.run());
  ENGINE_RETURN_IF_ERROR(flatten(root, "", *out.file, zip, prefix, out));
  if (out.tensors.empty()) return Corrupt("torch file: no tensors in " + path);
  return out;
}

}  // namespace dynalm
