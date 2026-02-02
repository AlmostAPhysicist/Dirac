# ============================================
# gates.jl — Sparse Symbolic Quantum Gates
# ============================================
#
# Design rule:
#
#   - Gates NEVER run global cleanup scans
#   - Only touched amplitudes are updated
#   - Exact zeros are deleted immediately via setindex!
#
# Default:
#
#   H(ψ) applies to ALL qubits
#   H(ψ, i) applies only to qubit i
#
# Controlled gates:
#
#   CX(ψ, control, target)
#
# ============================================

export X, Y, Z, H, CX, CY, CZ, CNOT, SWAP, CCX, Toffoli

# ============================================
# Internal Guards
# ============================================

@inline function _check_qubit(ψ::State, i::Int)
    (1 <= i <= ψ.n) || throw(KetError("Qubit index $i out of range for n=$(ψ.n)."))
    return nothing
end

@inline _tostate(obj) = obj isa Ket ? State(obj) : obj

const _INV_SQRT2 = inv(sqrt(2))

# ============================================
# Universal Gate Engine (generic + optimized)
#
# Rule contract (single-qubit gates):
#   rule(b::UInt64, n::Int, i::Int) -> NTuple{K,Tuple{UInt64,ComplexF64}} where K∈{1,2}
# ============================================

function apply_gate(rule, obj)
    ψ = _tostate(obj)
    out = ψ
    @inbounds for i in 1:ψ.n
        out = apply_gate(rule, out, i)
    end
    return out
end

function apply_gate(rule, obj, i::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, i)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, 2 * length(ψ.amps)) # safe upper bound for 1q rules
    out = State(out_dict, ψ.n)

    @inbounds for (b, a) in ψ.amps
        for (b2, c) in rule(b, ψ.n, i)
            _addamp!(out_dict, b2, a * c)
        end
    end

    return out
end

# ============================================
# Basis Rewrite Rules (UInt64 basis -> small term tuples)
# ============================================

@inline X_rule(b::UInt64, n::Int, i::Int) =
    ((flipbit(b, n, i), 1.0 + 0im),)

@inline function Z_rule(b::UInt64, n::Int, i::Int)
    phase = ((b & mask(n, i)) != 0) ? (-1.0 + 0im) : (1.0 + 0im)
    return ((b, phase),)
end

@inline function Y_rule(b::UInt64, n::Int, i::Int)
    bit = (b & mask(n, i)) != 0
    coeff = bit ? (-im) : (im)
    return ((flipbit(b, n, i), coeff),)
end

@inline function H_rule(b::UInt64, n::Int, i::Int)
    m = mask(n, i)
    bit = (b & m) != 0
    b0 = b & ~m
    b1 = b | m
    c0 = _INV_SQRT2
    c1 = (bit ? -_INV_SQRT2 : _INV_SQRT2)
    return ((b0, c0), (b1, c1))
end

# ============================================
# Public Gate API (rules routed through apply_gate)
# ============================================

X(obj) = apply_gate(X_rule, obj)
Y(obj) = apply_gate(Y_rule, obj)
Z(obj) = apply_gate(Z_rule, obj)
H(obj) = apply_gate(H_rule, obj)

X(obj, i::Int) = apply_gate(X_rule, obj, i)
Y(obj, i::Int) = apply_gate(Y_rule, obj, i)
Z(obj, i::Int) = apply_gate(Z_rule, obj, i)
H(obj, i::Int) = apply_gate(H_rule, obj, i)

# (The older rule-based apply_gate(rule, ...) + *_rule methods can remain or be removed later;
# these wrappers now use the generic rule engine above.)

# ============================================
# Controlled Gates (No Cleanup Needed)
# ============================================

function CX(obj, c::Int, t::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, c)
    _check_qubit(ψ, t)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps))
    out = State(out_dict, ψ.n)

    mc = mask(ψ.n, c)
    @inbounds for (b, a) in ψ.amps
        newb = ((b & mc) != 0) ? flipbit(b, ψ.n, t) : b
        _addamp!(out_dict, newb, a)
    end
    return out
end


function CZ(obj, c::Int, t::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, c)
    _check_qubit(ψ, t)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps))
    out = State(out_dict, ψ.n)

    mc = mask(ψ.n, c)
    mt = mask(ψ.n, t)
    @inbounds for (b, a) in ψ.amps
        _addamp!(out_dict, b, ((b & mc) != 0 && (b & mt) != 0) ? -a : a)
    end
    return out
end


function CY(obj, c::Int, t::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, c)
    _check_qubit(ψ, t)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps))
    out = State(out_dict, ψ.n)

    mc = mask(ψ.n, c)
    mt = mask(ψ.n, t)
    @inbounds for (b, a) in ψ.amps
        if (b & mc) == 0
            _addamp!(out_dict, b, a)
        else
            bit = (b & mt) != 0
            coeff = bit ? -im : im
            _addamp!(out_dict, flipbit(b, ψ.n, t), a * coeff)
        end
    end
    return out
end


"""
    CNOT(obj, c, t)

Alias for CX.
"""
CNOT(args...) = CX(args...)


# ============================================
# SWAP Gate
# ============================================

"""
    SWAP(ψ, i, j)

Swap qubits i and j.

Works on Ket or State.
"""
function SWAP(obj, i::Int, j::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, i)
    _check_qubit(ψ, j)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps))
    out = State(out_dict, ψ.n)

    mi = mask(ψ.n, i)
    mj = mask(ψ.n, j)

    @inbounds for (b, a) in ψ.amps
        bi = (b & mi) != 0
        bj = (b & mj) != 0
        newb = b
        if bi != bj
            newb ⊻= mi
            newb ⊻= mj
        end
        _addamp!(out_dict, newb, a)
    end
    return out
end


# ============================================
# Toffoli Gate (CCX)
# ============================================

"""
    CCX(ψ, c1, c2, t)

Controlled-Controlled-X (Toffoli gate).

Flips target iff both controls are 1.
"""
function CCX(obj, c1::Int, c2::Int, t::Int)
    ψ = _tostate(obj)
    _check_qubit(ψ, c1)
    _check_qubit(ψ, c2)
    _check_qubit(ψ, t)

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps))
    out = State(out_dict, ψ.n)

    m1 = mask(ψ.n, c1)
    m2 = mask(ψ.n, c2)
    @inbounds for (b, a) in ψ.amps
        newb = ((b & m1) != 0 && (b & m2) != 0) ? flipbit(b, ψ.n, t) : b
        _addamp!(out_dict, newb, a)
    end
    return out
end


"""
    Toffoli(ψ, c1, c2, t)

Alias for CCX.
"""
Toffoli(args...) = CCX(args...)
