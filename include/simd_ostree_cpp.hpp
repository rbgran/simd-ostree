// simd_ostree_cpp.hpp — header-only C++17 shim: simd_ostree::ordered_set<uint32_t / uint64_t>
// Drop-in for std::set<T> plus the order-statistic methods of __gnu_pbds::tree
// (order_of_key / find_by_order), backed by the AVX-512 order-statistic B+Trees.
//
// Compile with -O3 -march=native (AVX-512F required). T::MAX is reserved as the internal
// empty-slot sentinel of the underlying tree, so it is stored in a side flag; the full value
// range of T is therefore supported exactly like std::set<T>.
#pragma once

#include <cstdint>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>
#include <initializer_list>
#include <iterator>
#include <type_traits>

extern "C++" {
#include "os_btree_avx512_w32.h"
#include "os_btree_avx512_u64.h"
}

namespace simd_ostree {

namespace detail {
template <class T> struct tree_traits;

template <> struct tree_traits<std::uint32_t> {
    using tree_type = OSBT32AVX512;
    static void init(tree_type* t) { osbt32_init(t); }
    static void destroy(tree_type* t) { osbt32_destroy(t); }
    static bool insert(tree_type* t, std::uint32_t k) { return osbt32_insert(t, k); }
    static bool erase(tree_type* t, std::uint32_t k) { return osbt32_erase(t, k); }
    static bool contains(const tree_type* t, std::uint32_t k) { return osbt32_contains(t, k); }
    static std::uint32_t rank(const tree_type* t, std::uint32_t k) { return osbt32_rank(t, k); }
    static std::uint32_t select(const tree_type* t, std::uint32_t k) { return osbt32_select(t, k); }
    static std::uint32_t lower_bound(const tree_type* t, std::uint32_t k) { return osbt32_lower_bound(t, k); }
    static std::size_t size(const tree_type* t) { return t->size; }
    static void select_batch(const tree_type* t, const std::uint32_t* ks, std::uint32_t* out, std::uint32_t n) {
        osbt32_select_batch(t, ks, out, n);
    }
    static void contains_batch(const tree_type* t, const std::uint32_t* ks, std::uint8_t* out, std::uint32_t n) {
        osbt32_contains_batch(t, ks, out, n);
    }
};

template <> struct tree_traits<std::uint64_t> {
    using tree_type = OSBT64AVX512;
    static void init(tree_type* t) { osbt64_init(t); }
    static void destroy(tree_type* t) { osbt64_destroy(t); }
    static bool insert(tree_type* t, std::uint64_t k) { return osbt64_insert(t, k); }
    static bool erase(tree_type* t, std::uint64_t k) { return osbt64_erase(t, k); }
    static bool contains(const tree_type* t, std::uint64_t k) { return osbt64_contains(t, k); }
    static std::uint32_t rank(const tree_type* t, std::uint64_t k) { return osbt64_rank(t, k); }
    static std::uint64_t select(const tree_type* t, std::uint32_t k) { return osbt64_select(t, k); }
    static std::uint64_t lower_bound(const tree_type* t, std::uint64_t k) { return osbt64_lower_bound(t, k); }
    static std::size_t size(const tree_type* t) { return t->size; }
    static void select_batch(const tree_type* t, const std::uint32_t* ks, std::uint64_t* out, std::uint32_t n) {
        osbt64_select_batch(t, ks, out, n);
    }
};
}  // namespace detail

template <class T>
class ordered_set {
    static_assert(std::is_same<T, std::uint32_t>::value || std::is_same<T, std::uint64_t>::value,
                  "simd_ostree::ordered_set supports uint32_t and uint64_t keys");
    using traits = detail::tree_traits<T>;
    using tree_type = typename traits::tree_type;

public:
    using key_type = T;
    using value_type = T;
    using size_type = std::size_t;

    // Random-access const iterator over the sorted elements (index-based via select()).
    class const_iterator {
    public:
        using iterator_category = std::random_access_iterator_tag;
        using value_type = T;
        using difference_type = std::ptrdiff_t;
        using pointer = const T*;
        using reference = T;

        const_iterator() : s_(nullptr), i_(0) {}
        const_iterator(const ordered_set* s, std::size_t i) : s_(s), i_(i) {}
        T operator*() const { return *s_->find_by_order(i_); }
        T operator[](difference_type n) const { return *(*this + n); }
        const_iterator& operator++() { ++i_; return *this; }
        const_iterator operator++(int) { const_iterator t = *this; ++i_; return t; }
        const_iterator& operator--() { --i_; return *this; }
        const_iterator operator--(int) { const_iterator t = *this; --i_; return t; }
        const_iterator& operator+=(difference_type n) { i_ = static_cast<std::size_t>(static_cast<difference_type>(i_) + n); return *this; }
        const_iterator& operator-=(difference_type n) { return *this += -n; }
        friend const_iterator operator+(const_iterator it, difference_type n) { it += n; return it; }
        friend const_iterator operator+(difference_type n, const_iterator it) { it += n; return it; }
        friend const_iterator operator-(const_iterator it, difference_type n) { it -= n; return it; }
        friend difference_type operator-(const const_iterator& a, const const_iterator& b) {
            return static_cast<difference_type>(a.i_) - static_cast<difference_type>(b.i_);
        }
        friend bool operator==(const const_iterator& a, const const_iterator& b) { return a.i_ == b.i_; }
        friend bool operator!=(const const_iterator& a, const const_iterator& b) { return a.i_ != b.i_; }
        friend bool operator<(const const_iterator& a, const const_iterator& b) { return a.i_ < b.i_; }
        friend bool operator>(const const_iterator& a, const const_iterator& b) { return a.i_ > b.i_; }
        friend bool operator<=(const const_iterator& a, const const_iterator& b) { return a.i_ <= b.i_; }
        friend bool operator>=(const const_iterator& a, const const_iterator& b) { return a.i_ >= b.i_; }
        std::size_t index() const { return i_; }

    private:
        const ordered_set* s_;
        std::size_t i_;
    };
    using iterator = const_iterator;

    ordered_set() : has_max_(false) { traits::init(&t_); }
    ordered_set(std::initializer_list<T> il) : ordered_set() { for (T v : il) insert(v); }
    template <class It, class = typename std::iterator_traits<It>::iterator_category>
    ordered_set(It first, It last) : ordered_set() { for (; first != last; ++first) insert(static_cast<T>(*first)); }

    ~ordered_set() { traits::destroy(&t_); }

    ordered_set(const ordered_set& o) : ordered_set() { for (T v : o) insert(v); }
    ordered_set& operator=(const ordered_set& o) {
        if (this != &o) { clear(); for (T v : o) insert(v); }
        return *this;
    }
    ordered_set(ordered_set&& o) noexcept : t_(o.t_), has_max_(o.has_max_) {
        o.t_ = tree_type{};
        traits::init(&o.t_);
        o.has_max_ = false;
    }
    ordered_set& operator=(ordered_set&& o) noexcept {
        if (this != &o) {
            traits::destroy(&t_);
            t_ = o.t_;
            has_max_ = o.has_max_;
            o.t_ = tree_type{};
            traits::init(&o.t_);
            o.has_max_ = false;
        }
        return *this;
    }

    // ---- std::set-compatible API ----
    std::pair<const_iterator, bool> insert(T k) {
        std::size_t pos = order_of_key(k);
        bool inserted;
        if (k == sentinel()) { inserted = !has_max_; has_max_ = true; }
        else inserted = traits::insert(&t_, k);
        return {const_iterator(this, pos), inserted};
    }
    template <class It>
    void insert(It first, It last) { for (; first != last; ++first) insert(static_cast<T>(*first)); }

    // Erases key k; returns number of elements removed (0 or 1), like std::set::erase(key).
    std::size_t erase(T k) {
        if (k == sentinel()) { bool w = has_max_; has_max_ = false; return w ? 1 : 0; }
        return traits::erase(&t_, k) ? 1 : 0;
    }
    const_iterator erase(const_iterator it) {
        std::size_t i = it.index();
        std::optional<T> v = find_by_order(i);
        if (v) erase(*v);
        return const_iterator(this, i);
    }

    bool contains(T k) const {
        if (k == sentinel()) return has_max_;
        return traits::contains(&t_, k);
    }
    std::size_t count(T k) const { return contains(k) ? 1 : 0; }
    std::size_t size() const { return traits::size(&t_) + (has_max_ ? 1 : 0); }
    bool empty() const { return size() == 0; }
    void clear() { traits::destroy(&t_); traits::init(&t_); has_max_ = false; }

    const_iterator begin() const { return const_iterator(this, 0); }
    const_iterator end() const { return const_iterator(this, size()); }
    const_iterator cbegin() const { return begin(); }
    const_iterator cend() const { return end(); }

    // Iterator to the first element >= k (end() if none).
    const_iterator lower_bound(T k) const { return const_iterator(this, order_of_key(k)); }
    // Iterator to the first element > k (end() if none).
    const_iterator upper_bound(T k) const { return const_iterator(this, order_of_key(k) + count(k)); }
    const_iterator find(T k) const { return contains(k) ? lower_bound(k) : end(); }

    // ---- __gnu_pbds::tree order-statistic API ----
    // Number of elements strictly less than k.
    std::size_t order_of_key(T k) const {
        if (k == sentinel()) return traits::size(&t_);
        return traits::rank(&t_, k);
    }
    // Element at sorted position idx, or std::nullopt if idx >= size().
    std::optional<T> find_by_order(std::size_t idx) const {
        std::size_t n = traits::size(&t_);
        if (idx < n) return traits::select(&t_, static_cast<std::uint32_t>(idx));
        if (idx == n && has_max_) return sentinel();
        return std::nullopt;
    }

    // ---- convenience ----
    // Smallest element >= k, or nullopt.
    std::optional<T> lower_bound_val(T k) const {
        std::size_t r = order_of_key(k);
        return find_by_order(r);
    }
    std::optional<T> min() const { return find_by_order(0); }
    std::optional<T> max() const { std::size_t n = size(); return n ? find_by_order(n - 1) : std::nullopt; }

    std::vector<T> to_vector() const {
        std::vector<T> v;
        v.reserve(size());
        for (std::size_t i = 0, n = size(); i < n; ++i) v.push_back(*find_by_order(i));
        return v;
    }

    // Bulk membership test.
    std::vector<std::uint8_t> contains_batch(const std::vector<T>& keys) const {
        std::vector<std::uint8_t> out(keys.size());
        contains_batch(keys.data(), out.data(), keys.size());
        return out;
    }
    void contains_batch(const T* keys, std::uint8_t* out, std::size_t n) const {
        for (std::size_t i = 0; i < n; ++i) out[i] = contains(keys[i]) ? 1 : 0;
    }
    // Bulk order statistics; out[i] = element at index ks[i], or T::MAX if ks[i] >= size()
    // (ambiguous only if T::MAX itself is stored at that position; use find_by_order then).
    void select_batch(const std::uint32_t* ks, T* out, std::size_t n) const {
        std::size_t tree_n = traits::size(&t_);
        if (!has_max_) {
            std::size_t i = 0;
            for (; i + 0 < n;) {
                std::size_t chunk = n - i > 0xFFFFFFFFu ? 0xFFFFFFFFu : n - i;
                traits::select_batch(&t_, ks + i, out + i, static_cast<std::uint32_t>(chunk));
                i += chunk;
            }
            return;
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::optional<T> v = find_by_order(ks[i]);
            out[i] = v ? *v : sentinel();
        }
        (void)tree_n;
    }
    std::vector<std::optional<T>> select_batch(const std::vector<std::size_t>& ks) const {
        std::vector<std::optional<T>> out;
        out.reserve(ks.size());
        for (std::size_t k : ks) out.push_back(find_by_order(k));
        return out;
    }

    friend bool operator==(const ordered_set& a, const ordered_set& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0, n = a.size(); i < n; ++i)
            if (*a.find_by_order(i) != *b.find_by_order(i)) return false;
        return true;
    }
    friend bool operator!=(const ordered_set& a, const ordered_set& b) { return !(a == b); }

private:
    static constexpr T sentinel() { return static_cast<T>(~T(0)); }
    tree_type t_;
    bool has_max_;
};

using ordered_set32 = ordered_set<std::uint32_t>;
using ordered_set64 = ordered_set<std::uint64_t>;

}  // namespace simd_ostree
