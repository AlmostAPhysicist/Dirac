# ============================================
# state.jl — Sparse Quantum Superposition States
# ============================================
#
# A State represents a sparse quantum superposition:
#
#     |ψ> = Σₓ αₓ |x>
#
# Stored internally as:
#
#     Dict{UInt64, ComplexF64}
#
# Indexing:
#
#   ψ[Ket("01")]   amplitude of |01>
#   ψ["01"]        amplitude of |01>
#   ψ[basis]       amplitude by integer basis index
#   ψ[i]           amplitude by dense ordering (i=1 → |00..0>)
#
# Mutation:
#
#   ψ["11"] = α
#   ψ[3]    = -im
#
# Performance rule:
#
#   - No global cleanup on assignment
#   - Exact zeros are deleted immediately (O(1))
#   - Manual cleanup exists for floating noise
#
# ============================================

export State, normalize, normalize!, cleanup!

import Base: +, -, *, getindex, setindex!, ==


# --------------------------------------------
# State Type
# --------------------------------------------

mutable struct State
    amps::Dict{UInt64,ComplexF64}
    n::Int
end


# --------------------------------------------
# Ket → State Promotion
# --------------------------------------------

State(k::Ket) = State(Dict(k.state => 1.0 + 0im), k.n)
State(s::State) = s


# --------------------------------------------
# Manual Cleanup Tool (Optional)
# --------------------------------------------

"""
    cleanup!(ψ; tol=1e-14)

Remove amplitudes with magnitude below tolerance.
This is NOT run automatically during gates.
"""
function cleanup!(ψ::State; tol=1e-14)
    # Don't collect keys - filter directly
    filter!(p -> abs(p.second) >= tol, ψ.amps)
    ψ
end


# --------------------------------------------
# Sorted Display
# --------------------------------------------

function Base.show(io::IO, ψ::State)
    for b in sort!(collect(keys(ψ.amps)))
        bits = bitstring(b)[end-ψ.n+1:end]
        println(io, ψ.amps[b], " |", bits, ">")
    end
end


# ============================================
# Indexing (Amplitude Access)
# ============================================

@inline getindex(ψ::State, k::Ket) =
    get(ψ.amps, k.state, 0.0 + 0im)

@inline getindex(ψ::State, s::AbstractString) =
    ψ[Ket(s)]

@inline getindex(ψ::State, b::Integer) =
    get(ψ.amps, UInt64(b), 0.0 + 0im)

@inline function getindex(ψ::State, i::Int)
    basis = UInt64(i - 1)
    get(ψ.amps, basis, 0.0 + 0im)
end


# ============================================
# Mutation (FAST + LOCAL ZERO DELETION)
# ============================================

"""
Internal helper: set amplitude with exact-zero deletion.
"""
function _setamp!(ψ::State, key::UInt64, val)
    α = ComplexF64(val)

    if α == 0
        delete!(ψ.amps, key)
    else
        ψ.amps[key] = α
    end
end

@inline function setindex!(ψ::State, val, k::Ket)
    _setamp!(ψ, k.state, val)
end

@inline setindex!(ψ::State, val, s::AbstractString) =
    setindex!(ψ, val, Ket(s))

@inline function setindex!(ψ::State, val, i::Int)
    _setamp!(ψ, UInt64(i - 1), val)
end

@inline function setindex!(ψ::State, val, b::Integer)
    _setamp!(ψ, UInt64(b), val)
end


# ============================================
# Linear Algebra Operations
# ============================================

@inline function _addamp!(amps::Dict{UInt64,ComplexF64}, key::UInt64, δ)
    newv = get(amps, key, 0.0 + 0im) + ComplexF64(δ)
    if newv == 0
        delete!(amps, key)
    else
        amps[key] = newv
    end
    return nothing
end

function +(ψ::State, ϕ::State)
    ψ.n != ϕ.n && throw(KetError("Cannot add states with different n."))

    out_dict = copy(ψ.amps)
    for (b, a) in ϕ.amps
        _addamp!(out_dict, b, a)
    end
    return State(out_dict, ψ.n)
end

function -(ψ::State, ϕ::State)
    ψ.n != ϕ.n && throw(KetError("Cannot subtract states with different n."))

    out_dict = copy(ψ.amps)
    for (b, a) in ϕ.amps
        _addamp!(out_dict, b, -a)
    end
    return State(out_dict, ψ.n)
end

function *(c::Number, ψ::State)
    c == 0 && return State(Dict{UInt64,ComplexF64}(), ψ.n)
    c == 1 && return State(copy(ψ.amps), ψ.n)

    out = Dict{UInt64,ComplexF64}()
    sizehint!(out, length(ψ.amps))

    for (b, a) in ψ.amps
        out[b] = c * a
    end

    State(out, ψ.n)
end

@inline *(ψ::State, c::Number) = c * ψ


# ============================================
# Promotion: Ket Arithmetic Lifts Automatically
# ============================================

+(a::Ket, b::Ket) = State(a) + State(b)
+(a::Ket, ψ::State) = State(a) + ψ
+(ψ::State, a::Ket) = ψ + State(a)

-(a::Ket, b::Ket) = State(a) - State(b)
-(a::Ket, ψ::State) = State(a) - ψ
-(ψ::State, a::Ket) = ψ - State(a)

*(c::Number, a::Ket) = c * State(a)


# ============================================
# Normalization
# ============================================

"""
    normalize(ψ)

Return a normalized copy of ψ.
"""
function normalize(ψ::State)
    isempty(ψ.amps) && throw(KetError("Cannot normalize the zero state."))

    nrm2 = mapreduce(abs2, +, values(ψ.amps); init=0.0)
    nrm = sqrt(nrm2)
    nrm == 0 && throw(KetError("Cannot normalize the zero state."))

    out = Dict{UInt64,ComplexF64}()
    sizehint!(out, length(ψ.amps))

    for (b, a) in ψ.amps
        out[b] = a / nrm
    end

    State(out, ψ.n)
end


"""
    normalize!(ψ)

Normalize ψ in-place.
"""
function normalize!(ψ::State)
    isempty(ψ.amps) && throw(KetError("Cannot normalize the zero state."))

    nrm2 = mapreduce(abs2, +, values(ψ.amps); init=0.0)
    nrm = sqrt(nrm2)
    nrm == 0 && throw(KetError("Cannot normalize the zero state."))

    for b in keys(ψ.amps)
        ψ.amps[b] /= nrm
    end

    ψ
end


# ============================================
# Inner Product ⟨ψ|ϕ⟩
# ============================================

export inner

"""
    inner(ψ, ϕ)

Compute the inner product:

    ⟨ψ|ϕ⟩ = Σᵦ conj(ψᵦ) * ϕᵦ

Sparse-optimized: iterates over smaller dict.
"""
function inner(ψ::State, ϕ::State)
    ψ.n != ϕ.n && throw(KetError("Inner product requires same n."))

    if length(ψ.amps) <= length(ϕ.amps)
        s = 0.0 + 0im
        for (b, a) in ψ.amps
            s += conj(a) * get(ϕ.amps, b, 0.0 + 0im)
        end
        return s
    else
        s = 0.0 + 0im
        for (b, a) in ϕ.amps
            s += conj(get(ψ.amps, b, 0.0 + 0im)) * a
        end
        return s
    end
end

@inline inner(a::Ket, b::Ket) = inner(State(a), State(b))
@inline inner(a::Ket, ψ::State) = inner(State(a), ψ)
@inline inner(ψ::State, a::Ket) = inner(ψ, State(a))


# ============================================
# Tensor Product: State ⊗ State
# ============================================

export tensor

"""
    tensor(ψ, ϕ)

Tensor product of two sparse states:

    |ψ⟩ ⊗ |ϕ⟩

Basis mapping:

    |a⟩ ⊗ |b⟩ → |(a<<m) + b⟩
"""
function tensor(ψ::State, ϕ::State)
    if isempty(ψ.amps) || isempty(ϕ.amps)
        return State(Dict{UInt64,ComplexF64}(), ψ.n + ϕ.n)
    end

    out_dict = Dict{UInt64,ComplexF64}()
    sizehint!(out_dict, length(ψ.amps) * length(ϕ.amps))

    for (a, α) in ψ.amps
        for (b, β) in ϕ.amps
            newbasis = (a << ϕ.n) | b
            _addamp!(out_dict, newbasis, α * β)
        end
    end

    return State(out_dict, ψ.n + ϕ.n)
end

# ============================================
# Tensor Product Promotion Wrappers
# ============================================

"""
    tensor(ψ::State, k::Ket)

Allow tensor between a State and a Ket.
"""
tensor(ψ::State, k::Ket) = tensor(ψ, State(k))


"""
    tensor(k::Ket, ψ::State)

Allow tensor between a Ket and a State.
"""
tensor(k::Ket, ψ::State) = tensor(State(k), ψ)


⊗(ψ::State, ϕ::State) = tensor(ψ, ϕ)
⊗(ψ::State, k::Ket) = tensor(ψ, k)
⊗(k::Ket, ψ::State) = tensor(k, ψ)

@inline function ==(ψ::State, ϕ::State)
    ψ.n == ϕ.n && ψ.amps == ϕ.amps
end



