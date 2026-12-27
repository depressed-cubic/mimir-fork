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

/// The factors of a `core.nat.mul` tree. Multiplication on `Nat` is associative
/// and commutative, so this is the canonical view for comparing product terms
/// that the one-step `core.nat` normalizer left associated differently.
void collect_factors(const Def* x, DefVec& out) {
    if (auto m = Axm::isa(core::nat::mul, x)) {
        auto [a, b] = m->arg()->projs<2>();
        collect_factors(a->zonk(), out);
        collect_factors(b->zonk(), out);
    } else {
        out.push_back(x->zonk());
    }
}

/// Equality of two `Nat` terms up to associativity and commutativity of `*`.
///
/// `Def::cmp` only sees the shape of the `Def` DAG, so `(T*U)*s`, `T*(U*s)` and
/// `U*(T*s)` are three different nodes. Flattening both sides into a factor
/// multiset is sound (it is exactly AC-equality) and lets `coalesce` decide
/// merges whose stride products were merely written with different parentheses.
///
/// The multiset is keyed by node identity: `World::unify` interns every `Def`,
/// so two equal factors *are* the same pointer (`Def::cmp` itself short-circuits
/// on `a == b`, as does `core::ncmp::e`). That keeps this linear, where a
/// comparison-based match would be `n log n` at best — `Def::cmp` is only a
/// partial order (`Cmp::U` for distinct mutables), so sorting factors needs the
/// gid tiebreak that `Def::less` warns about.
bool mul_equal(const Def* a, const Def* b) {
    if (Def::cmp(a->zonk(), b->zonk()) == Def::Cmp::E) return true;

    DefVec fa, fb;
    collect_factors(a, fa);
    collect_factors(b, fb);
    if (fa.size() != fb.size()) return false;

    std::unordered_map<const Def*, size_t> count;
    count.reserve(fa.size());
    for (auto x : fa) ++count[x];
    for (auto y : fb) {
        auto it = count.find(y);
        if (it == count.end() || it->second == 0) return false;
        --it->second;
    }
    return true; // equal sizes + every y consumed a distinct x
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

/// Lean-exact `Nat` divisibility and division (total on zero).
bool nat_dvd(u64 a, u64 b) { return a == 0 ? b == 0 : b % a == 0; }
u64 nat_div(u64 a, u64 b) { return b == 0 ? 0 : a / b; }

/// Overflow-checked unsigned multiplication.
std::optional<u64> checked_mul(u64 a, u64 b) {
    if (a != 0 && b > std::numeric_limits<u64>::max() / a) return {};
    return a * b;
}

/// Collects literal leaf extents left-to-right; returns `false` if any leaf is symbolic.
bool collect_lit_leaves(const View& v, std::vector<u64>& out) {
    if (v.is_leaf) {
        auto l = Lit::isa<u64>(v.val);
        if (!l) return false;
        out.push_back(*l);
        return true;
    }

    for (auto k : v.kids) {
        auto kv = view(k);
        if (!kv || !collect_lit_leaves(*kv, out)) return false;
    }
    return true;
}

/// `StrideDiv (shape, d)` as a type: `[]` when valid, `⊥` when violated, `nullptr` when stuck.
const Def* stride_div_ty(World& w, const View& vsh, const Def* d_def) {
    auto ld = Lit::isa<u64>(d_def);
    if (!ld) return nullptr;

    std::vector<u64> leaves;
    if (!collect_lit_leaves(vsh, leaves)) return nullptr;

    u64 p = 1;
    for (u64 s : leaves) {
        if (!nat_dvd(p, *ld) && !nat_dvd(*ld, p)) return w.type_bot();
        auto np = checked_mul(p, s);
        if (!np) return nullptr;
        p = *np;
    }
    if (!nat_dvd(p, *ld) && !nat_dvd(*ld, p)) return w.type_bot();
    return w.sigma();
}

/// `ShapeDiv (shape, s, d)` as a type: `[]` when valid, `⊥` when violated, `nullptr` when stuck.
const Def* shape_div_ty(World& w, const View& vsh, const Def* s_def, const Def* d_def) {
    auto ls = Lit::isa<u64>(s_def);
    auto ld = Lit::isa<u64>(d_def);
    if (!ls || !ld) return nullptr;

    std::vector<u64> leaves;
    if (!collect_lit_leaves(vsh, leaves)) return nullptr;

    u64 p = 1;
    for (u64 ext : leaves) {
        if (!(*ld > p) && !nat_dvd(nat_div(p, *ld), *ls)) return w.type_bot();
        auto np = checked_mul(p, ext);
        if (!np) return nullptr;
        p = *np;
    }
    u64 total = p;
    if (!(*ls <= 1 || *ld == 0 || *ls <= total / *ld)) return w.type_bot();
    return w.sigma();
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
/// truncating extents by `s_cur`. `a`'s shape leaves must be literals; stride
/// leaves may be arbitrary `Def`s.
bool comp_leaf_rec(World& w,
                   const Def* it,
                   const View& ash,
                   const View& ast,
                   u64& d_cur,
                   u64& s_cur,
                   const Def*& out_sh,
                   const Def*& out_st) {
    if (ash.is_leaf) {
        if (!ast.is_leaf) return false;
        auto s_lit = Lit::isa<u64>(ash.val);
        if (!s_lit) return false;

        u64 k         = std::gcd(*s_lit, d_cur);
        u64 s1        = (k == 0) ? 0 : (*s_lit / k);
        const Def* d1 = w.call(core::nat::mul, Defs{ast.val, w.lit_nat(d_cur)});
        d_cur         = (k == 0) ? 0 : (d_cur / k);

        u64 s2;
        if (s_cur == 0 || s1 == 0) {
            s2    = 0;
            s_cur = 1;
        } else if (s1 <= s_cur) {
            s2    = s1;
            s_cur = s_cur / s1;
        } else {
            s2    = s_cur;
            s_cur = 1;
        }

        out_sh = make_leaf(w, it, w.lit_nat(s2));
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
        auto ls = Lit::isa<u64>(bsh.val);
        auto ld = Lit::isa<u64>(bst.val);
        if (!ls || !ld) return nullptr;

        u64 d_cur      = *ld;
        u64 s_cur      = *ls;
        const Def* osh = nullptr;
        const Def* ost = nullptr;
        if (!comp_leaf_rec(w, it, ash, ast, d_cur, s_cur, osh, ost)) return nullptr;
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

/// Extracts literal `(extent, stride)` leaves, drops `s == 1` and `d == 0`, and
/// stably sorts ascending by stride (Lean's `_sort_by_stride`).
std::optional<std::vector<std::pair<u64, u64>>> extract_sorted_active_dims(const View& ash, const View& ast) {
    std::vector<Dim> raw;
    if (!collect_pairs(ash, ast, raw)) return {};

    std::vector<std::pair<u64, u64>> active;
    active.reserve(raw.size());
    for (auto [s_def, d_def] : raw) {
        auto ls = Lit::isa<u64>(s_def);
        auto ld = Lit::isa<u64>(d_def);
        if (!ls || !ld) return {};
        if (*ls == 1 || *ld == 0) continue;
        active.emplace_back(*ls, *ld);
    }

    std::stable_sort(active.begin(), active.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
    return active;
}

/// Evaluates `Complementable (a, m)`: returns `true`/`false` if decided, `std::nullopt` on overflow.
std::optional<bool> check_complement_div(const std::vector<std::pair<u64, u64>>& active, u64 m) {
    u64 cur = 1;
    for (auto [s, d] : active) {
        if (cur == 0 || s == 0 || !nat_dvd(cur, d)) return false;
        auto next = checked_mul(s, d);
        if (!next) return {};
        cur = *next;
    }
    return cur > 0 && nat_dvd(cur, m) && m > 0;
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
    auto lm     = Lit::isa<u64>(m);
    auto va_sh  = view(a->proj(3, 0));
    auto va_st  = view(a->proj(3, 1));
    if (!lm || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};
    auto ok = check_complement_div(*active, *lm);
    if (!ok) return {};
    return *ok ? w.sigma() : w.type_bot();
}

const Def* normalize_mk_complementable(const Def* type, const Def*, const Def* arg) {
    auto& w     = type->world();
    auto [a, m] = arg->projs<2>();
    auto lm     = Lit::isa<u64>(m);
    auto va_sh  = view(a->proj(3, 0));
    auto va_st  = view(a->proj(3, 1));
    if (!lm || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};
    auto ok = check_complement_div(*active, *lm);
    if (!ok) return {};
    if (!*ok) a->blame("layout is not complementable to bound").bail();
    return w.tuple();
}

const Def* normalize_complement_checked(const Def* type, const Def*, const Def* arg) {
    auto& w        = type->world();
    auto [a, m, _] = arg->projs<3>();
    auto lm        = Lit::isa<u64>(m);
    auto va_sh     = view(a->proj(3, 0));
    auto va_st     = view(a->proj(3, 1));
    if (!lm || !va_sh || !va_st) return {};

    auto active = extract_sorted_active_dims(*va_sh, *va_st);
    if (!active) return {};

    std::vector<Dim> raw_gaps;
    raw_gaps.reserve(active->size() + 1);
    u64 cur = 1;
    for (auto [s, d] : *active) {
        if (cur == 0 || s == 0 || !nat_dvd(cur, d)) return {};
        raw_gaps.emplace_back(w.lit_nat(d / cur), w.lit_nat(cur));
        auto next = checked_mul(s, d);
        if (!next) return {};
        cur = *next;
    }
    if (cur == 0 || *lm == 0 || !nat_dvd(cur, *lm)) return {};
    raw_gaps.emplace_back(w.lit_nat(*lm / cur), w.lit_nat(cur));

    return dims_to_coal_layout(w, type->proj(3, 0), coal_list(w, raw_gaps));
}

MIM_layout_NORMALIZER_IMPL

} // namespace mim::plug::layout
