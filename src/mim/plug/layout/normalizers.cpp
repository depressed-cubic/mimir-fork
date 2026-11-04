#include <algorithm>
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
const Def* congruent_ty(World& w, const View& a, const View& b) {
    if (a.is_leaf != b.is_leaf) return w.type_bot();
    if (a.is_leaf) return w.sigma();
    if (a.kids.size() != b.kids.size()) return w.type_bot();

    DefVec tys;
    for (size_t i = 0; i != a.kids.size(); ++i) {
        auto ka = view(a.kids[i]);
        auto kb = view(b.kids[i]);
        if (!ka || !kb) return nullptr;
        auto t = congruent_ty(w, *ka, *kb);
        if (!t) return nullptr;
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

/// Lean's `_list_to_coal_layout`: a rank-1 layout, wrapped in a single child when it has >1 dim.
const Def* coal_layout(World& w, const Def* it, const View& sh, const View& st) {
    std::vector<Dim> dims;
    if (!collect_pairs(sh, st, dims)) return nullptr;

    auto ds = coal_list(w, dims);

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

MIM_layout_NORMALIZER_IMPL

} // namespace mim::plug::layout
