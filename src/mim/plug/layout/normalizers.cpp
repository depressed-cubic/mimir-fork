#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mim/axm.h>
#include <mim/def.h>
#include <mim/tuple.h>
#include <mim/union.h>
#include <mim/world.h>

#include "mim/plug/core/core.h"
#include "mim/plug/layout/layout.h"

namespace mim::plug::layout {

namespace {

/// A concrete `IntTuple` value unrolled for structural matching.
struct View {
    bool is_leaf;
    const Def* val; ///< `leaf`: the extent; `nest`: the child count `n`.
    DefVec kids;    ///< `nest` only.

    static View leaf(const Def* a) { return View{true, a, {}}; }
};

/// Matches a *constructor* value; a variable (dynamic shape) yields `std::nullopt`.
std::optional<View> view(const Def* t) {
    auto inj = t->isa<Inj>();
    if (!inj) return {};

    if (inj->index() == 0) return View::leaf(inj->value());

    auto pair = inj->value();
    if (!pair->isa<Tuple>()) return {};
    auto [n, xs] = pair->projs<2>();
    auto ln      = Lit::isa<u64>(n);
    if (!ln) return {};

    // `«0; T»` -> `[]` and `«1; T»` -> `T`, so the child list degenerates for `n < 2`.
    DefVec kids;
    if (*ln == 1)
        kids.push_back(xs);
    else if (*ln >= 2)
        for (u64 i = 0; i != *ln; ++i)
            kids.push_back(xs->proj(*ln, i));

    return View{false, n, std::move(kids)};
}

/// The product of all leaves (Lean's `size`); `nullptr` if a nested value is dynamic.
const Def* size_of(World& w, const View& v) {
    if (v.is_leaf) return v.val;

    const Def* res = w.lit_nat(1);
    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv) return nullptr;
        auto s = size_of(w, *kv);
        if (!s) return nullptr;
        res = w.call(core::nat::mul, Defs{res, s});
    }
    return res;
}

/// `Coord shape` as a type: `Idx` at a leaf, a product of `Coord` at a nest.
const Def* coord_ty(World& w, const View& v) {
    if (v.is_leaf) return w.type_idx(v.val);

    DefVec tys;
    tys.reserve(v.kids.size());
    for (auto k : v.kids)
        tys.push_back(w.app(w.annex<Coord>(), k));
    return w.sigma(tys);
}

/// Pushes a *Nat* index `xn` into `Coord shape`.
const Def* build_coord(World& w, const View& v, const Def* xn) {
    if (v.is_leaf) return w.call<core::idx>(w.lit_nat(0), v.val, xn);

    DefVec kids;
    const Def* prefix = w.lit_nat(1);
    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv) return nullptr;
        auto sz = size_of(w, *kv);
        if (!sz) return nullptr;
        auto q = w.call(core::nat::div, Defs{xn, prefix});
        auto r = w.call(core::nat::rem, Defs{q, sz});
        auto c = build_coord(w, *kv, r);
        if (!c) return nullptr;
        kids.push_back(c);
        prefix = w.call(core::nat::mul, Defs{prefix, sz});
    }
    return w.tuple(kids);
}

/// Pulls a `Coord shape` out to a *Nat* index (first axis most minor).
const Def* coord_to_idx_nat(World& w, const View& v, const Def* c) {
    if (v.is_leaf) return w.call<core::bitcast>(w.type_nat(), c);

    const Def* res = w.lit_nat(0);
    for (size_t i = v.kids.size(); i-- != 0;) {
        auto kv = view(v.kids[i]);
        if (!kv) return nullptr;
        auto idx = coord_to_idx_nat(w, *kv, c->proj(v.kids.size(), i));
        if (!idx) return nullptr;
        auto sz = size_of(w, *kv);
        if (!sz) return nullptr;
        res = w.call(core::nat::add, Defs{idx, w.call(core::nat::mul, Defs{sz, res})});
    }
    return res;
}

/// Forgets the bounds of `c: Coord shape`, yielding an `IntTuple`.
const Def* erase_rec(World& w, const Def* it, const View& v, const Def* c) {
    if (v.is_leaf) return w.inj(it, 0, w.call<core::bitcast>(w.type_nat(), c));

    DefVec kids;
    for (size_t i = 0; i != v.kids.size(); ++i) {
        auto kv = view(v.kids[i]);
        if (!kv) return nullptr;
        auto e = erase_rec(w, it, *kv, c->proj(v.kids.size(), i));
        if (!e) return nullptr;
        kids.push_back(e);
    }
    return w.inj(it, 1, w.tuple({w.lit_nat(kids.size()), w.tuple(kids)}));
}

/// `Congruent a b` as a type: `[]` (unit) when congruent, `⊥` when not.
/// Reduces one level on `nest` even when children are symbolic so `pair`
/// typechecks in pure MimIR.
const Def* congruent_ty(World& w, const View& a, const View& b) {
    if (a.is_leaf != b.is_leaf) return w.type_bot();
    if (a.is_leaf) return w.sigma();
    if (a.kids.size() != b.kids.size()) return w.type_bot();

    DefVec tys;
    tys.reserve(a.kids.size());
    for (size_t i = 0; i != a.kids.size(); ++i) {
        auto t = w.app(w.annex<Congruent>(), Defs{a.kids[i], b.kids[i]});
        if (t == w.type_bot()) return t;
        tys.push_back(t);
    }
    return w.sigma(tys);
}

/// The canonical inhabitant of `Congruent a b`; `nullptr` for a non-congruent/`⊥` side.
const Def* mk_congruent_rec(World& w, const View& a, const View& b) {
    if (a.is_leaf != b.is_leaf) return nullptr;
    if (a.is_leaf) return w.tuple();
    if (a.kids.size() != b.kids.size()) return nullptr;

    DefVec pfs;
    for (size_t i = 0; i != a.kids.size(); ++i) {
        auto ka = view(a.kids[i]);
        auto kb = view(b.kids[i]);
        if (!ka || !kb) return nullptr;
        auto p = mk_congruent_rec(w, *ka, *kb);
        if (!p) return nullptr;
        pfs.push_back(p);
    }
    return w.tuple(pfs);
}

/// The nested inner product `Σ cᵢ · strideᵢ`.
const Def* crd2idx_rec(World& w, const View& sh, const View& st, const Def* c) {
    if (sh.is_leaf) {
        auto cv = w.call<core::bitcast>(w.type_nat(), c);
        return w.call(core::nat::mul, Defs{cv, st.val});
    }

    const Def* res = w.lit_nat(0);
    for (size_t i = 0; i != sh.kids.size(); ++i) {
        auto ksh = view(sh.kids[i]);
        auto kst = view(st.kids[i]);
        if (!ksh || !kst) return nullptr;
        auto t = crd2idx_rec(w, *ksh, *kst, c->proj(sh.kids.size(), i));
        if (!t) return nullptr;
        res = w.call(core::nat::add, Defs{res, t});
    }
    return res;
}

/// The number of scalar leaves (Lean's `Tuple.num_of_elem`).
std::optional<u64> count_leaves(const View& v) {
    if (v.is_leaf) return 1;

    u64 res = 0;
    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv) return {};
        auto n = count_leaves(*kv);
        if (!n) return {};
        res += *n;
    }
    return res;
}

const Def* make_leaf(World& w, const Def* it, const Def* v) { return w.inj(it, 0, v); }

const Def* make_nest(World& w, const Def* it, const DefVec& kids) {
    return w.inj(it, 1, w.tuple({w.lit_nat(kids.size()), w.tuple(kids)}));
}

bool collect_leaves(const View& v, DefVec& out) {
    if (v.is_leaf) {
        out.push_back(v.val);
        return true;
    }

    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv || !collect_leaves(*kv, out)) return false;
    }
    return true;
}

/// Colexicographic strides: each subtree is scaled by the sizes of its preceding siblings.
const Def* prefix_product_rec(World& w, const View& v, const Def* scale, const Def* it) {
    if (v.is_leaf) return make_leaf(w, it, scale);

    DefVec kids;
    const Def* prefix = scale;
    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv) return nullptr;
        auto pk = prefix_product_rec(w, *kv, prefix, it);
        if (!pk) return nullptr;
        kids.push_back(pk);
        auto sz = size_of(w, *kv);
        if (!sz) return nullptr;
        prefix = w.call(core::nat::mul, Defs{prefix, sz});
    }
    return make_nest(w, it, kids);
}

/// `[]` if `x` and `y` are provably equal, `⊥` if provably different, stuck otherwise.
const Def* same_nat(World& w, const Def* x, const Def* y) {
    if (x == y) return w.sigma();
    auto lx = Lit::isa<u64>(x);
    auto ly = Lit::isa<u64>(y);
    if (lx && ly) return *lx == *ly ? w.sigma() : w.type_bot();
    return nullptr;
}

/// `DomainCompatible a b` as a type: `[]` when true, `⊥` when false.
const Def* domain_compatible_ty(World& w, const View& a, const View& b) {
    if (a.is_leaf && b.is_leaf) return same_nat(w, a.val, b.val);
    if (a.is_leaf) return w.type_bot();
    if (b.is_leaf) {
        auto sz = size_of(w, a);
        if (!sz) return nullptr;
        return same_nat(w, sz, b.val);
    }

    if (a.kids.size() != b.kids.size()) return w.type_bot();

    DefVec tys;
    for (size_t i = 0; i != a.kids.size(); ++i) {
        auto ka = view(a.kids[i]);
        auto kb = view(b.kids[i]);
        if (!ka || !kb) return nullptr;
        auto t = domain_compatible_ty(w, *ka, *kb);
        if (!t) return nullptr;
        if (t == w.type_bot()) return t;
        tys.push_back(t);
    }
    return w.sigma(tys);
}

const Def* mk_domain_compatible_rec(World& w, const View& a, const View& b) {
    if (a.is_leaf && b.is_leaf) {
        auto t = same_nat(w, a.val, b.val);
        if (!t || t == w.type_bot()) return nullptr;
        return w.tuple();
    }

    if (a.is_leaf) return nullptr;
    if (b.is_leaf) {
        auto sz = size_of(w, a);
        if (!sz) return nullptr;
        auto t = same_nat(w, sz, b.val);
        if (!t || t == w.type_bot()) return nullptr;
        return w.tuple();
    }

    if (a.kids.size() != b.kids.size()) return nullptr;

    DefVec pfs;
    for (size_t i = 0; i != a.kids.size(); ++i) {
        auto ka = view(a.kids[i]);
        auto kb = view(b.kids[i]);
        if (!ka || !kb) return nullptr;
        auto p = mk_domain_compatible_rec(w, *ka, *kb);
        if (!p) return nullptr;
        pfs.push_back(p);
    }
    return w.tuple(pfs);
}

/// A `Layout` value whose congruence proof is re-established for the given shape/stride.
const Def* layout_value(World& w, const Def* it, const Def* shape, const Def* stride) {
    auto vsh = view(shape);
    auto vst = view(stride);
    if (!vsh || !vst) return nullptr;
    auto pf = mk_congruent_rec(w, *vsh, *vst);
    if (!pf) return nullptr;
    return w.tuple({shape, stride, pf});
}

using Dim = std::pair<const Def*, const Def*>;

bool collect_pairs(const View& sh, const View& st, std::vector<Dim>& out) {
    if (sh.is_leaf) {
        if (!st.is_leaf) return false;
        out.emplace_back(sh.val, st.val);
        return true;
    }

    if (st.is_leaf || sh.kids.size() != st.kids.size()) return false;
    for (size_t i = 0; i != sh.kids.size(); ++i) {
        auto ks = view(sh.kids[i]);
        auto kt = view(st.kids[i]);
        if (!ks || !kt || !collect_pairs(*ks, *kt, out)) return false;
    }
    return true;
}

/// Lean-exact `Nat` divisibility and division (total on zero).
bool nat_dvd(u64 a, u64 b) { return a == 0 ? b == 0 : b % a == 0; }
u64 nat_div(u64 a, u64 b) { return b == 0 ? 0 : a / b; }

/// Overflow-checked unsigned multiplication.
std::optional<u64> checked_mul(u64 a, u64 b) {
    if (a != 0 && b > std::numeric_limits<u64>::max() / a) return {};
    return a * b;
}

/// Three-valued logic for sound symbolic checks (`Unknown` stays stuck).
enum class Tri { False, True, Unknown };

/// Multiplicative normal form of a `core.nat.mul` tree: `coeff * Π syms`.
struct SymNat {
    u64 coeff = 1;
    DefVec syms;

    bool is_lit() const { return syms.empty(); }
    bool is_zero() const { return coeff == 0; }
    bool is_one() const { return coeff == 1 && syms.empty(); }
};

bool decompose_into(const Def* x, SymNat& out) {
    x = x->zonk();
    if (auto l = Lit::isa<u64>(x)) {
        if (*l == 0) {
            out.coeff = 0;
            out.syms.clear();
            return true;
        }
        auto next = checked_mul(out.coeff, *l);
        if (!next) return false;
        out.coeff = *next;
        return true;
    }
    if (auto m = Axm::isa(core::nat::mul, x)) {
        auto [a, b] = m->arg()->projs<2>();
        if (!decompose_into(a, out)) return false;
        if (out.coeff == 0) return true;
        return decompose_into(b, out);
    }
    out.syms.push_back(x);
    return true;
}

std::optional<SymNat> decompose(const Def* x) {
    SymNat sn;
    if (!decompose_into(x, sn)) return {};
    return sn;
}

const Def* rebuild(World& w, const SymNat& sn) {
    if (sn.coeff == 0) return w.lit_nat(0);
    if (sn.syms.empty()) return w.lit_nat(sn.coeff);

    const Def* res = (sn.coeff == 1) ? nullptr : w.lit_nat(sn.coeff);
    for (auto s : sn.syms)
        res = res ? w.call(core::nat::mul, Defs{res, s}) : s;
    return res;
}

/// Sound structural positivity check on `Nat` terms.
bool is_pos_def(const Def* x) {
    x = x->zonk();
    if (auto l = Lit::isa<u64>(x)) return *l > 0;
    if (auto a = Axm::isa(core::nat::add, x)) {
        auto [lhs, rhs] = a->arg()->projs<2>();
        return is_pos_def(lhs) || is_pos_def(rhs);
    }
    if (auto m = Axm::isa(core::nat::mul, x)) {
        auto [lhs, rhs] = m->arg()->projs<2>();
        return is_pos_def(lhs) && is_pos_def(rhs);
    }
    return false;
}

bool is_pos(const SymNat& sn) {
    if (sn.coeff == 0) return false;
    return std::all_of(sn.syms.begin(), sn.syms.end(), is_pos_def);
}

/// Multiset subtraction preserving the order of remaining elements in `big`.
std::optional<DefVec> subtract_syms(const DefVec& big, const DefVec& small) {
    if (small.empty()) return big;

    std::unordered_map<const Def*, size_t> need;
    need.reserve(small.size());
    for (auto s : small) ++need[s];

    DefVec rem;
    rem.reserve(big.size());
    size_t matched = 0;
    for (auto b : big) {
        auto it = need.find(b);
        if (it != need.end() && it->second > 0) {
            --it->second;
            ++matched;
        } else {
            rem.push_back(b);
        }
    }
    if (matched != small.size()) return {};
    return rem;
}

std::optional<SymNat> sym_mul(const SymNat& a, const SymNat& b) {
    if (a.is_zero() || b.is_zero()) return SymNat{0, {}};
    auto c = checked_mul(a.coeff, b.coeff);
    if (!c) return {};
    DefVec syms;
    syms.reserve(a.syms.size() + b.syms.size());
    syms.insert(syms.end(), a.syms.begin(), a.syms.end());
    syms.insert(syms.end(), b.syms.begin(), b.syms.end());
    return SymNat{*c, std::move(syms)};
}

bool sym_equal(const SymNat& a, const SymNat& b) {
    if (a.coeff != b.coeff || a.syms.size() != b.syms.size()) return false;
    return subtract_syms(a.syms, b.syms).has_value();
}

/// Sound tri-state symbolic divisibility `a ∣ b`.
Tri sym_dvd(const SymNat& a, const SymNat& b) {
    if (a.is_lit() && b.is_lit()) return nat_dvd(a.coeff, b.coeff) ? Tri::True : Tri::False;
    if (b.is_zero()) return Tri::True;
    if (a.is_zero()) return is_pos(b) ? Tri::False : Tri::Unknown;
    if (nat_dvd(a.coeff, b.coeff) && subtract_syms(b.syms, a.syms)) return Tri::True;
    return Tri::Unknown;
}

/// Exact symbolic quotient `b / a` when `a` is non-zero and structurally divides `b`.
std::optional<SymNat> sym_div(const SymNat& b, const SymNat& a) {
    if (a.is_zero()) return {};
    if (b.is_zero()) return SymNat{0, {}};
    if (!nat_dvd(a.coeff, b.coeff)) return {};
    auto rem = subtract_syms(b.syms, a.syms);
    if (!rem) return {};
    return SymNat{b.coeff / a.coeff, std::move(*rem)};
}

/// Sound tri-state symbolic inequality `a ≤ b`.
Tri sym_le(const SymNat& a, const SymNat& b) {
    if (a.is_lit() && b.is_lit()) return a.coeff <= b.coeff ? Tri::True : Tri::False;
    if (a.is_zero()) return Tri::True;
    if (b.is_zero()) return is_pos(a) ? Tri::False : Tri::Unknown;
    if (sym_dvd(a, b) == Tri::True && is_pos(b)) return Tri::True;
    if (auto q = sym_div(a, b); q && is_pos(a)) {
        if (q->is_one()) return Tri::True;
        if (q->coeff >= 2 && is_pos(*q)) return Tri::False;
    }
    return Tri::Unknown;
}

/// Equality of two `Nat` terms up to associativity and commutativity of `*`
/// (plus literal-factor folding via `SymNat`).
bool mul_equal(const Def* a, const Def* b) {
    if (Def::cmp(a->zonk(), b->zonk()) == Def::Cmp::E) return true;

    auto sa = decompose(a);
    auto sb = decompose(b);
    if (!sa || !sb) return false;
    return sym_equal(*sa, *sb);
}

/// Lean's `_coal_list`: drop unit dims and merge contiguous neighbours, right-to-left.
///
/// Best effort, and total: it never bails. An extent that is not *provably* `1`
/// is kept rather than dropped (a kept unit dim adds `0` to every address and
/// `1` to the size, so this is sound, only unoptimal), and two neighbours merge
/// only when `y.stride = x.extent * x.stride` is *decided* on the interned `Def`
/// graph (up to `*`-associativity/commutativity). Everything else is left
/// unmerged — an uncoalesced layout is still a correct layout, whereas bailing
/// out would leave a `layout.coalesce_checked` that no backend can lower.
std::vector<Dim> coal_list(World& w, const std::vector<Dim>& dims) {
    auto is_one = [](const Def* x) {
        auto l = Lit::isa<u64>(x);
        return l && *l == 1;
    };

    // Accumulated inner-to-outer and reversed once at the end, so the loop is
    // linear: the Lean original conses onto a list, but a C++ vector would pay
    // a shift per unmerged dim if the outer dims were inserted at the front.
    std::vector<Dim> acc;
    acc.reserve(dims.size());
    for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
        auto [s, d] = *it;
        if (acc.empty()) {
            acc.emplace_back(s, d);
            continue;
        }

        auto [ys, yd] = acc.back();

        if (is_one(s)) continue;
        if (is_one(ys)) {
            acc.back() = Dim{s, d};
            continue;
        }

        // `y.stride == x.extent * x.stride`, decided on the `Def` DAG up to
        // `*`-associativity/commutativity: the graph cannot tell `(T*U)*s` from
        // `U*(T*s)`, so `mul_equal` flattens both. Anything still undecidable
        // (e.g. two distinct vars) keeps both dims.
        auto product = w.call(core::nat::mul, Defs{s, d});
        if (mul_equal(yd, product))
            acc.back() = Dim{w.call(core::nat::mul, Defs{s, ys}), d};
        else
            acc.emplace_back(s, d);
    }
    std::reverse(acc.begin(), acc.end());
    return acc;
}

/// Builds a rank-1 layout from already-coalesced `(extent, stride)` pairs,
/// wrapping in a single child when there is more than one dimension.
const Def* dims_to_coal_layout(World& w, const Def* it, const std::vector<Dim>& ds) {
    if (ds.empty()) return layout_value(w, it, make_leaf(w, it, w.lit_nat(1)), make_leaf(w, it, w.lit_nat(1)));
    if (ds.size() == 1) return layout_value(w, it, make_leaf(w, it, ds[0].first), make_leaf(w, it, ds[0].second));

    DefVec shapes, strides;
    for (auto [s, d] : ds) {
        shapes.push_back(make_leaf(w, it, s));
        strides.push_back(make_leaf(w, it, d));
    }

    DefVec one_shape, one_stride;
    one_shape.push_back(make_nest(w, it, shapes));
    one_stride.push_back(make_nest(w, it, strides));
    return layout_value(w, it, make_nest(w, it, one_shape), make_nest(w, it, one_stride));
}

/// Lean's `_list_to_coal_layout`: a rank-1 layout, wrapped in a single child when it has >1 dim.
const Def* coal_layout(World& w, const Def* it, const View& sh, const View& st) {
    std::vector<Dim> dims;
    if (!collect_pairs(sh, st, dims)) return nullptr;

    return dims_to_coal_layout(w, it, coal_list(w, dims));
}

/// Lean's `coalesce`/`coalesce_s`: recurse into `input`, fully coalescing at every leaf.
const Def* coalesce_rec(World& w, const Def* it, const View& sh, const View& st, const View& input) {
    if (input.is_leaf) return coal_layout(w, it, sh, st);

    if (sh.is_leaf || st.is_leaf || sh.kids.size() != input.kids.size()) return nullptr;

    DefVec shapes, strides;
    for (size_t i = 0; i != input.kids.size(); ++i) {
        auto ks = view(sh.kids[i]);
        auto kt = view(st.kids[i]);
        auto ki = view(input.kids[i]);
        if (!ks || !kt || !ki) return nullptr;
        auto sub = coalesce_rec(w, it, *ks, *kt, *ki);
        if (!sub) return nullptr;
        shapes.push_back(sub->proj(3, 0));
        strides.push_back(sub->proj(3, 1));
    }
    return layout_value(w, it, make_nest(w, it, shapes), make_nest(w, it, strides));
}

/// `StrideDiv (shape, d)` as a type: `[]` when valid, `⊥` when violated, `nullptr` when stuck.
const Def* stride_div_ty(World& w, const View& vsh, const Def* d_def) {
    auto d_sn = decompose(d_def);
    if (!d_sn) return nullptr;

    DefVec leaves;
    if (!collect_leaves(vsh, leaves)) return nullptr;

    SymNat p{1, {}};
    bool any_unknown = false;
    for (auto s_def : leaves) {
        auto r1 = sym_dvd(p, *d_sn);
        auto r2 = sym_dvd(*d_sn, p);
        if (r1 == Tri::False && r2 == Tri::False) return w.type_bot();
        if (r1 != Tri::True && r2 != Tri::True) any_unknown = true;

        auto s_sn = decompose(s_def);
        auto np   = s_sn ? sym_mul(p, *s_sn) : std::nullopt;
        if (!np) return nullptr;
        p = std::move(*np);
    }
    auto r1 = sym_dvd(p, *d_sn);
    auto r2 = sym_dvd(*d_sn, p);
    if (r1 == Tri::False && r2 == Tri::False) return w.type_bot();
    if (r1 != Tri::True && r2 != Tri::True) any_unknown = true;

    return any_unknown ? nullptr : w.sigma();
}

/// `ShapeDiv (shape, s, d)` as a type: `[]` when valid, `⊥` when violated, `nullptr` when stuck.
/// Includes the `s ≤ p / d` disjunct so truncated compositions finishing before mode `r` pass.
const Def* shape_div_ty(World& w, const View& vsh, const Def* s_def, const Def* d_def) {
    auto s_sn = decompose(s_def);
    auto d_sn = decompose(d_def);
    if (!s_sn || !d_sn) return nullptr;

    DefVec leaves;
    if (!collect_leaves(vsh, leaves)) return nullptr;

    SymNat p{1, {}};
    bool any_unknown = false;
    for (auto ext_def : leaves) {
        if (p.is_lit() && d_sn->is_lit()) {
            if (!(d_sn->coeff > p.coeff)) {
                SymNat q{nat_div(p.coeff, d_sn->coeff), {}};
                auto r1 = sym_dvd(q, *s_sn);
                auto r2 = sym_le(*s_sn, q);
                if (r1 == Tri::False && r2 == Tri::False) return w.type_bot();
                if (r1 != Tri::True && r2 != Tri::True) any_unknown = true;
            }
        } else if (sym_dvd(p, *d_sn) == Tri::True && is_pos(*d_sn)) {
            // `d = p * k > 0`: either `k == 1` (`p / d == 1 ∣ s`) or `k >= 2` (`d > p`).
        } else if (auto q = sym_div(p, *d_sn)) {
            auto r1 = sym_dvd(*q, *s_sn);
            auto r2 = sym_le(*s_sn, *q);
            if (r1 == Tri::False && r2 == Tri::False) return w.type_bot();
            if (r1 != Tri::True && r2 != Tri::True) any_unknown = true;
        } else {
            any_unknown = true;
        }

        auto ext_sn = decompose(ext_def);
        auto np     = ext_sn ? sym_mul(p, *ext_sn) : std::nullopt;
        if (!np) return nullptr;
        p = std::move(*np);
    }

    if (!(s_sn->is_lit() && s_sn->coeff <= 1)) {
        auto sd = sym_mul(*s_sn, *d_sn);
        if (!sd) {
            any_unknown = true;
        } else {
            auto r = sym_le(*sd, p);
            if (r == Tri::False && ((s_sn->is_lit() && s_sn->coeff > 1) || (s_sn->coeff >= 2 && is_pos(*s_sn))))
                return w.type_bot();
            if (r != Tri::True) any_unknown = true;
        }
    }
    return any_unknown ? nullptr : w.sigma();
}

/// `Composable (a, b)` as a type; reduces structurally on `nest`.
const Def* composable_ty(World& w, const Def* a, const View& vb_sh, const View& vb_st, const Def* b_pf) {
    if (vb_sh.is_leaf != vb_st.is_leaf) return w.type_bot();
    if (vb_sh.is_leaf) {
        auto t1 = w.app(w.annex<StrideDiv>(), Defs{a->proj(3, 0), vb_st.val});
        auto t2 = w.app(w.annex<ShapeDiv>(), Defs{a->proj(3, 0), vb_sh.val, vb_st.val});
        if (t1 == w.type_bot() || t2 == w.type_bot()) return w.type_bot();
        return w.sigma({t1, t2});
    }
    if (vb_sh.kids.size() != vb_st.kids.size()) return w.type_bot();

    DefVec tys;
    tys.reserve(vb_sh.kids.size());
    for (size_t i = 0; i != vb_sh.kids.size(); ++i) {
        auto child_b = w.tuple({vb_sh.kids[i], vb_st.kids[i], b_pf->proj(vb_sh.kids.size(), i)});
        auto t       = w.app(w.app(w.annex<Composable>(), a), child_b);
        if (t == w.type_bot()) return t;
        tys.push_back(t);
    }
    return w.sigma(tys);
}

/// Canonical inhabitant of `Composable (a, b)`; returns `nullptr` while any sub-check is stuck.
const Def* mk_composable_rec(World& w, const Def* a, const View& vb_sh, const View& vb_st, const Def* b_pf) {
    if (vb_sh.is_leaf != vb_st.is_leaf) return nullptr;
    if (vb_sh.is_leaf) {
        auto va_sh = view(a->proj(3, 0));
        if (!va_sh) return nullptr;
        auto t1 = stride_div_ty(w, *va_sh, vb_st.val);
        auto t2 = shape_div_ty(w, *va_sh, vb_sh.val, vb_st.val);
        if (!t1 || !t2 || t1 == w.type_bot() || t2 == w.type_bot()) return nullptr;
        return w.tuple({w.tuple(), w.tuple()});
    }
    if (vb_sh.kids.size() != vb_st.kids.size()) return nullptr;

    DefVec pfs;
    pfs.reserve(vb_sh.kids.size());
    for (size_t i = 0; i != vb_sh.kids.size(); ++i) {
        auto ks = view(vb_sh.kids[i]);
        auto kt = view(vb_st.kids[i]);
        if (!ks || !kt) return nullptr;
        auto p = mk_composable_rec(w, a, *ks, *kt, b_pf->proj(vb_sh.kids.size(), i));
        if (!p) return nullptr;
        pfs.push_back(p);
    }
    return w.tuple(pfs);
}

/// Walks `a`'s shape/stride tree left-to-right, applying `_delta d_cur` and
/// truncating extents by `s_cur` using symbolic factor-multiset division.
bool comp_leaf_rec(World& w,
                   const Def* it,
                   const View& ash,
                   const View& ast,
                   SymNat& d_cur,
                   SymNat& s_cur,
                   const Def*& out_sh,
                   const Def*& out_st) {
    if (ash.is_leaf) {
        if (!ast.is_leaf) return false;
        auto s_sn = decompose(ash.val);
        if (!s_sn) return false;

        // Step 1: `_delta` with symbolic divisibility fast paths.
        const Def* d1 = w.call(core::nat::mul, Defs{ast.val, rebuild(w, d_cur)});
        SymNat s1;
        if (s_sn->is_lit() && d_cur.is_lit()) {
            u64 k = std::gcd(s_sn->coeff, d_cur.coeff);
            s1    = SymNat{(k == 0) ? 0 : (s_sn->coeff / k), {}};
            d_cur = SymNat{(k == 0) ? 0 : (d_cur.coeff / k), {}};
        } else if (auto qd = sym_div(d_cur, *s_sn)) {
            s1    = SymNat{1, {}};
            d_cur = std::move(*qd);
        } else if (auto qs = sym_div(*s_sn, d_cur)) {
            s1    = std::move(*qs);
            d_cur = SymNat{1, {}};
        } else {
            return false;
        }

        // Step 2: truncate `s1` by `s_cur`.
        SymNat s2;
        if (s1.is_lit() && s_cur.is_lit()) {
            if (s_cur.coeff == 0 || s1.coeff == 0) {
                s2    = SymNat{0, {}};
                s_cur = SymNat{1, {}};
            } else if (s1.coeff <= s_cur.coeff) {
                s2    = SymNat{s1.coeff, {}};
                s_cur = SymNat{s_cur.coeff / s1.coeff, {}};
            } else {
                s2    = SymNat{s_cur.coeff, {}};
                s_cur = SymNat{1, {}};
            }
        } else if (s_cur.is_zero() || s1.is_zero()) {
            s2    = SymNat{0, {}};
            s_cur = SymNat{1, {}};
        } else if (s_cur.is_one()) {
            if (!is_pos(s1)) return false;
            s2    = SymNat{1, {}};
            s_cur = SymNat{1, {}};
        } else if (s1.is_one()) {
            if (!is_pos(s_cur)) return false;
            s2 = SymNat{1, {}};
        } else if (auto qs = sym_div(s_cur, s1); qs && is_pos(s_cur)) {
            s2    = std::move(s1);
            s_cur = std::move(*qs);
        } else if (sym_dvd(s_cur, s1) == Tri::True && is_pos(s1)) {
            s2    = std::move(s_cur);
            s_cur = SymNat{1, {}};
        } else {
            return false;
        }

        out_sh = make_leaf(w, it, rebuild(w, s2));
        out_st = make_leaf(w, it, d1);
        return true;
    }

    if (ast.is_leaf || ash.kids.size() != ast.kids.size()) return false;
    DefVec shapes, strides;
    shapes.reserve(ash.kids.size());
    strides.reserve(ash.kids.size());
    for (size_t i = 0; i != ash.kids.size(); ++i) {
        auto ks = view(ash.kids[i]);
        auto kt = view(ast.kids[i]);
        if (!ks || !kt) return false;
        const Def* csh = nullptr;
        const Def* cst = nullptr;
        if (!comp_leaf_rec(w, it, *ks, *kt, d_cur, s_cur, csh, cst)) return false;
        shapes.push_back(csh);
        strides.push_back(cst);
    }
    out_sh = make_nest(w, it, shapes);
    out_st = make_nest(w, it, strides);
    return true;
}

/// Composes `a` with `b` recursively across `b`'s nesting.
const Def* compose_rec(World& w, const Def* it, const View& ash, const View& ast, const View& bsh, const View& bst) {
    if (bsh.is_leaf != bst.is_leaf) return nullptr;
    if (bsh.is_leaf) {
        auto s_cur = decompose(bsh.val);
        auto d_cur = decompose(bst.val);
        if (!s_cur || !d_cur) return nullptr;

        const Def* osh = nullptr;
        const Def* ost = nullptr;
        if (!comp_leaf_rec(w, it, ash, ast, *d_cur, *s_cur, osh, ost)) return nullptr;
        return layout_value(w, it, osh, ost);
    }

    if (bsh.kids.size() != bst.kids.size()) return nullptr;
    DefVec shapes, strides;
    shapes.reserve(bsh.kids.size());
    strides.reserve(bsh.kids.size());
    for (size_t i = 0; i != bsh.kids.size(); ++i) {
        auto kbs = view(bsh.kids[i]);
        auto kbt = view(bst.kids[i]);
        if (!kbs || !kbt) return nullptr;
        auto sub = compose_rec(w, it, ash, ast, *kbs, *kbt);
        if (!sub) return nullptr;
        shapes.push_back(sub->proj(3, 0));
        strides.push_back(sub->proj(3, 1));
    }
    return layout_value(w, it, make_nest(w, it, shapes), make_nest(w, it, strides));
}

struct SymDim {
    SymNat s;
    u64 d;
};

/// Extracts `(extent, stride)` leaves, drops literal `s == 1` and `d == 0`,
/// requires literal strides on active dims, and stably sorts ascending by stride.
std::optional<std::vector<SymDim>> extract_sorted_active_dims(const View& ash, const View& ast) {
    std::vector<Dim> raw;
    if (!collect_pairs(ash, ast, raw)) return {};

    std::vector<SymDim> active;
    active.reserve(raw.size());
    for (auto [s_def, d_def] : raw) {
        auto ls = Lit::isa<u64>(s_def);
        auto ld = Lit::isa<u64>(d_def);
        if ((ls && *ls == 1) || (ld && *ld == 0)) continue;
        if (!ld) return {};
        auto s_sn = decompose(s_def);
        if (!s_sn) return {};
        active.push_back(SymDim{std::move(*s_sn), *ld});
    }

    std::stable_sort(active.begin(), active.end(), [](const SymDim& x, const SymDim& y) { return x.d < y.d; });
    return active;
}

/// Evaluates `Complementable (a, m)` soundly using `SymNat` and `is_pos`.
Tri check_complement_div(const std::vector<SymDim>& active, const SymNat& m_sn) {
    SymNat cur{1, {}};
    bool any_unknown = false;
    for (const auto& dim : active) {
        auto d_sn = SymNat{dim.d, {}};
        if (cur.is_zero() || dim.s.is_zero()) return Tri::False;
        if (!is_pos(cur) || !is_pos(dim.s)) {
            any_unknown = true;
        }
        auto dvd = sym_dvd(cur, d_sn);
        if (dvd == Tri::False) return Tri::False;
        if (dvd == Tri::Unknown) any_unknown = true;

        auto next = sym_mul(dim.s, d_sn);
        if (!next) return Tri::Unknown;
        cur = std::move(*next);
    }
    if (cur.is_zero() || m_sn.is_zero()) return Tri::False;
    if (!is_pos(cur) || !is_pos(m_sn)) any_unknown = true;
    auto dvd = sym_dvd(cur, m_sn);
    if (dvd == Tri::False) return Tri::False;
    if (dvd == Tri::Unknown) any_unknown = true;
    return any_unknown ? Tri::Unknown : Tri::True;
}

} // namespace

const Def* normalize_coord_ty(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};
    return coord_ty(w, *v);
}

const Def* normalize_size(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};
    return size_of(w, *v);
}

const Def* normalize_rank(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};
    return v->is_leaf ? w.lit_nat(1) : v->val;
}

const Def* normalize_idx_to_coord(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [shape, x] = arg->projs<2>();
    auto v          = view(shape);
    if (!v) return {};
    auto xn = w.call<core::bitcast>(w.type_nat(), x);
    return build_coord(w, *v, xn);
}

const Def* normalize_coord_to_idx(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [shape, c] = arg->projs<2>();
    auto v          = view(shape);
    if (!v) return {};
    auto nat = coord_to_idx_nat(w, *v, c);
    if (!nat) return {};
    auto sz = size_of(w, *v);
    if (!sz) return {};
    return w.call<core::idx>(w.lit_nat(0), sz, nat);
}

const Def* normalize_erase(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [shape, c] = arg->projs<2>();
    auto v          = view(shape);
    if (!v) return {};
    return erase_rec(w, shape->type(), *v, c);
}

const Def* normalize_congruent_ty(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, b] = arg->projs<2>();
    auto va     = view(a);
    auto vb     = view(b);
    if (!va || !vb) return {};
    return congruent_ty(w, *va, *vb);
}

const Def* normalize_mk_congruent(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, b] = arg->projs<2>();
    auto va     = view(a);
    auto vb     = view(b);
    if (!va || !vb) return {};

    auto ty = congruent_ty(w, *va, *vb);
    if (!ty) return {};
    if (ty == w.type_bot()) a->blame("shape and stride are not congruent").bail();
    return mk_congruent_rec(w, *va, *vb);
}

const Def* normalize_crd2idx(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [l, c] = arg->projs<2>();
    auto vsh    = view(l->proj(3, 0));
    auto vst    = view(l->proj(3, 1));
    if (!vsh || !vst) return {};
    return crd2idx_rec(w, *vsh, *vst, c);
}

const Def* normalize_num_of_elem(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};
    auto n = count_leaves(*v);
    if (!n) return {};
    return w.lit_nat(*n);
}

const Def* normalize_prefix_product(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};
    return prefix_product_rec(w, *v, w.lit_nat(1), arg->type());
}

const Def* normalize_flatten(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();
    auto v  = view(arg);
    if (!v) return {};

    DefVec leaves;
    if (!collect_leaves(*v, leaves)) return {};
    return w.tuple(leaves);
}

const Def* normalize_domain_compatible_ty(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, b] = arg->projs<2>();
    auto va     = view(a);
    auto vb     = view(b);
    if (!va || !vb) return {};
    return domain_compatible_ty(w, *va, *vb);
}

const Def* normalize_mk_domain_compatible(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, b] = arg->projs<2>();
    auto va     = view(a);
    auto vb     = view(b);
    if (!va || !vb) return {};

    auto ty = domain_compatible_ty(w, *va, *vb);
    if (!ty) return {};
    if (ty == w.type_bot()) a->blame("input is not domain-compatible with shape").bail();
    return mk_domain_compatible_rec(w, *va, *vb);
}

const Def* normalize_pairs(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto vsh = view(arg->proj(3, 0));
    auto vst = view(arg->proj(3, 1));
    if (!vsh || !vst) return {};

    std::vector<Dim> dims;
    if (!collect_pairs(*vsh, *vst, dims)) return {};

    DefVec out;
    for (auto [s, d] : dims)
        out.push_back(w.tuple({s, d}));
    return w.tuple(out);
}

const Def* normalize_range_size(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto vsh = view(arg->proj(3, 0));
    auto vst = view(arg->proj(3, 1));
    if (!vsh || !vst) return {};

    // Fast paths for 1-leaf layouts avoid `(s - 1) + 1` getting stuck on symbolic `s`.
    if (vsh->is_leaf && vst->is_leaf) {
        if (auto ld = Lit::isa<u64>(vst->val)) {
            if (*ld == 1) return vsh->val;
            if (*ld == 0 && is_pos_def(vsh->val)) return w.lit_nat(1);
        }
    }

    auto sz = size_of(w, *vsh);
    if (!sz) return {};

    auto cond  = w.call(core::ncmp::l, Defs{w.lit_nat(0), sz});
    auto last  = w.call(core::nat::sub, Defs{sz, w.lit_nat(1)});
    auto coord = build_coord(w, *vsh, last);
    if (!coord) return {};
    auto addr = crd2idx_rec(w, *vsh, *vst, coord);
    if (!addr) return {};
    return w.select(cond, w.call(core::nat::add, Defs{addr, w.lit_nat(1)}), w.lit_nat(0));
}

const Def* normalize_range(const Def* type, const Def*, const Def* arg) {
    auto& w  = type->world();
    auto vsh = view(arg->proj(3, 0));
    auto vst = view(arg->proj(3, 1));
    if (!vsh || !vst) return {};

    auto sz = size_of(w, *vsh);
    if (!sz) return {};
    auto lsz = Lit::isa<u64>(sz);
    if (!lsz || *lsz >= w.flags().scalarize_threshold) return {};

    DefVec out;
    for (u64 i = 0; i != *lsz; ++i) {
        auto coord = build_coord(w, *vsh, w.lit_nat(i));
        if (!coord) return {};
        auto addr = crd2idx_rec(w, *vsh, *vst, coord);
        if (!addr) return {};
        out.push_back(addr);
    }
    return w.tuple(out);
}

const Def* normalize_concat(const Def* type, const Def*, const Def* arg) {
    auto& w = type->world();

    DefVec shapes, strides;
    const Def* cur = arg;
    while (true) {
        auto inj = cur->isa<Inj>();
        if (!inj) return {};
        if (inj->index() == 0) break; // nil

        auto payload = inj->value();
        auto head    = payload->proj(2, 0);
        shapes.push_back(head->proj(3, 0));
        strides.push_back(head->proj(3, 1));
        cur = payload->proj(2, 1);
    }

    auto it = type->proj(3, 0);
    return layout_value(w, it, make_nest(w, it, shapes), make_nest(w, it, strides));
}

const Def* normalize_coalesce_checked(const Def* type, const Def*, const Def* arg) {
    auto& w            = type->world();
    auto [l, input, _] = arg->projs<3>();
    auto vsh           = view(l->proj(3, 0));
    auto vst           = view(l->proj(3, 1));
    auto vin           = view(input);
    if (!vsh || !vst || !vin) return {};
    return coalesce_rec(w, type->proj(3, 0), *vsh, *vst, *vin);
}

const Def* normalize_stride_div_ty(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [shape, d] = arg->projs<2>();
    auto vsh        = view(shape);
    if (!vsh) return {};
    return stride_div_ty(w, *vsh, d);
}

const Def* normalize_mk_stride_div(const Def* type, const Def*, const Def* arg) {
    auto& w         = type->world();
    auto [shape, d] = arg->projs<2>();
    auto vsh        = view(shape);
    if (!vsh) return {};

    auto ty = stride_div_ty(w, *vsh, d);
    if (!ty) return {};
    if (ty == w.type_bot()) shape->blame("stride does not satisfy stride divisibility").bail();
    return w.tuple();
}

const Def* normalize_shape_div_ty(const Def* type, const Def*, const Def* arg) {
    auto& w            = type->world();
    auto [shape, s, d] = arg->projs<3>();
    auto vsh           = view(shape);
    if (!vsh) return {};
    return shape_div_ty(w, *vsh, s, d);
}

const Def* normalize_mk_shape_div(const Def* type, const Def*, const Def* arg) {
    auto& w            = type->world();
    auto [shape, s, d] = arg->projs<3>();
    auto vsh           = view(shape);
    if (!vsh) return {};

    auto ty = shape_div_ty(w, *vsh, s, d);
    if (!ty) return {};
    if (ty == w.type_bot()) shape->blame("shape and stride do not satisfy shape divisibility").bail();
    return w.tuple();
}

const Def* normalize_composable_ty(const Def* type, const Def* callee, const Def* arg) {
    auto& w    = type->world();
    auto a     = callee->as<App>()->arg();
    auto b     = arg;
    auto vb_sh = view(b->proj(3, 0));
    auto vb_st = view(b->proj(3, 1));
    if (!vb_sh || !vb_st) return {};
    return composable_ty(w, a, *vb_sh, *vb_st, b->proj(3, 2));
}

const Def* normalize_mk_composable(const Def* type, const Def* callee, const Def* arg) {
    auto& w    = type->world();
    auto a     = callee->as<App>()->arg();
    auto b     = arg;
    auto vb_sh = view(b->proj(3, 0));
    auto vb_st = view(b->proj(3, 1));
    if (!vb_sh || !vb_st) return {};

    auto ty = composable_ty(w, a, *vb_sh, *vb_st, b->proj(3, 2));
    if (ty == w.type_bot()) a->blame("layouts are not composable").bail();
    return mk_composable_rec(w, a, *vb_sh, *vb_st, b->proj(3, 2));
}

const Def* normalize_compose_checked(const Def* type, const Def* callee, const Def*) {
    auto& w      = type->world();
    auto [a, b]  = callee->as<App>()->uncurry_args<2>();
    auto va_sh   = view(a->proj(3, 0));
    auto va_st   = view(a->proj(3, 1));
    auto vb_sh   = view(b->proj(3, 0));
    auto vb_st   = view(b->proj(3, 1));
    if (!va_sh || !va_st || !vb_sh || !vb_st) return {};
    return compose_rec(w, type->proj(3, 0), *va_sh, *va_st, *vb_sh, *vb_st);
}

const Def* normalize_complementable_ty(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, m] = arg->projs<2>();
    auto m_sn   = decompose(m);
    auto va_sh  = view(a->proj(3, 0));
    auto va_st  = view(a->proj(3, 1));
    if (!m_sn || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};
    auto ok = check_complement_div(*active, *m_sn);
    if (ok == Tri::Unknown) return {};
    return ok == Tri::True ? w.sigma() : w.type_bot();
}

const Def* normalize_mk_complementable(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, m] = arg->projs<2>();
    auto m_sn   = decompose(m);
    auto va_sh  = view(a->proj(3, 0));
    auto va_st  = view(a->proj(3, 1));
    if (!m_sn || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};
    auto ok = check_complement_div(*active, *m_sn);
    if (ok == Tri::Unknown) return {};
    if (ok == Tri::False) a->blame("layout is not complementable to bound").bail();
    return w.tuple();
}

const Def* normalize_complement_checked(const Def* type, const Def*, const Def* arg) {
    auto& w        = type->world();
    auto [a, m, _] = arg->projs<3>();
    auto m_sn      = decompose(m);
    auto va_sh     = view(a->proj(3, 0));
    auto va_st     = view(a->proj(3, 1));
    if (!m_sn || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};
    if (check_complement_div(*active, *m_sn) != Tri::True) return {};

    std::vector<Dim> raw_gaps;
    raw_gaps.reserve(active->size() + 1);
    SymNat cur{1, {}};
    for (const auto& dim : *active) {
        auto d_sn = SymNat{dim.d, {}};
        auto gap  = sym_div(d_sn, cur);
        if (!gap) return {};
        raw_gaps.emplace_back(rebuild(w, *gap), rebuild(w, cur));
        auto next = sym_mul(dim.s, d_sn);
        if (!next) return {};
        cur = std::move(*next);
    }
    auto tail = sym_div(*m_sn, cur);
    if (!tail) return {};
    raw_gaps.emplace_back(rebuild(w, *tail), rebuild(w, cur));

    return dims_to_coal_layout(w, type->proj(3, 0), coal_list(w, raw_gaps));
}

MIM_layout_NORMALIZER_IMPL

} // namespace mim::plug::layout
