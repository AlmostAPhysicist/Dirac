# ============================================
# ket.jl — Basis Kets
# ============================================

export Ket, KetError, dim, tensor, ⊗, mask, flipbit

# --------------------------------------------
# Soft Error Type
# --------------------------------------------

struct KetError <: Exception
    msg::String
end

Base.showerror(io::IO, e::KetError) = print(io, "KetError: ", e.msg)

# --------------------------------------------
# Ket Type (Immutable Basis Label)
# --------------------------------------------

struct Ket
    state::UInt64
    n::Int

    function Ket(state::UInt64, n::Int)
        n < 1 && throw(KetError("Ket must have n ≥ 1 qubit."))
        n > 64 && throw(KetError("Ket with n=$n cannot be represented in UInt64 (max n=64)."))

        maxdim = UInt64(1) << n
        state ≥ maxdim && throw(KetError(
            "Invalid basis index: state=$state too large for n=$n (max=$(maxdim-1))."
        ))

        new(state, n)
    end
end

# --------------------------------------------
# Constructors
# --------------------------------------------

Ket() = Ket(0, 1)

Ket(i::Integer) = Ket(i, 1)

@inline function _parsebits01(s::AbstractString)
    n = ncodeunits(s)
    n > 64 && throw(KetError("Ket string too long for UInt64 (length=$n)."))

    v = UInt64(0)
    @inbounds for c in codeunits(s)
        v <<= 1
        if c == 0x30          # '0'
        # no-op
        elseif c == 0x31      # '1'
            v |= UInt64(1)
        else
            throw(KetError("Ket(\"$s\") must contain only 0/1."))
        end
    end
    return v, Int(n)
end

function Ket(s::AbstractString)
    v, n = _parsebits01(s)
    Ket(v, n)
end

function Ket(s::AbstractString, n::Int)
    v, _ = _parsebits01(s)
    Ket(v, n)
end

function Ket(i::Integer, n::Int)
    i < 0 && throw(KetError("State index cannot be negative: $i"))
    state = UInt64(i)
    state >= (UInt64(1) << n) && throw(KetError("State $i requires at least $(ndigits(i, base=2)) qubits, but n=$n."))
    Ket(state, n)
end

# --------------------------------------------
# Dimension
# --------------------------------------------

dim(k::Ket) = 1 << k.n

# --------------------------------------------
# Display
# --------------------------------------------

function Base.show(io::IO, k::Ket)
    bits = bitstring(k.state)[end-k.n+1:end]
    print(io, "|", bits, ">")
end

# --------------------------------------------
# Bit Helpers
# --------------------------------------------

@inline mask(k::Ket, i::Int) = UInt64(1) << (k.n - i)

@inline flipbit(k::Ket, i::Int) = Ket(k.state ⊻ mask(k, i), k.n)

@inline flipbit(state::UInt64, n::Int, i::Int) = state ⊻ mask(n, i)

@inline flipbit(state::Integer, n::Int, i::Int) = flipbit(UInt64(state), n, i)

# Fast versions that work directly on (state, n) pairs
@inline mask(n::Int, i::Int) = UInt64(1) << (n - i)

# --------------------------------------------
# Tensor Product
# --------------------------------------------

function tensor(a::Ket, b::Ket)
    Ket((a.state << b.n) | b.state, a.n + b.n)
end

⊗(a::Ket, b::Ket) = tensor(a, b)
