using LinearAlgebra
using Dirac
using SparseArrays
using Random

const DEFAULT_N = 8
const DEFAULT_REPS = 200
const DEFAULT_DEPTH = 20
const DEFAULT_SEED = 1234

# What each parameter means:
#   n     : number of qubits
#   reps  : number of repetitions for averaging
#   depth : circuit depth (number of gates)
#   seed  : RNG seed for random circuits

# --------------------------------------------
# Dense linear-algebra approach (explicit operators)
# (kept; used for "matrix cached" and "matrix rebuild+apply" baselines)
# --------------------------------------------

const H2 = ComplexF64[1 1; 1 -1] / sqrt(2)
const X2 = ComplexF64[0 1; 1 0]
const Y2 = ComplexF64[0 -im; im 0]
const Z2 = ComplexF64[1 0; 0 -1]
const I2 = Matrix{ComplexF64}(I, 2, 2)

@inline function _mask_msb(n::Int, i::Int)
    return UInt64(1) << (n - i)
end

function _kron_chain(mats::Vector{AbstractMatrix{ComplexF64}})
    out = mats[1]
    @inbounds for j in 2:length(mats)
        out = kron(out, mats[j])
    end
    return out
end

function dense_single_qubit_op(n::Int, i::Int, gate::AbstractMatrix{ComplexF64})
    mats = Vector{AbstractMatrix{ComplexF64}}(undef, n)
    @inbounds for q in 1:n
        mats[q] = (q == i) ? gate : I2
    end
    return _kron_chain(mats)
end

function dense_cnot_op(n::Int, c::Int, t::Int)
    dim = 1 << n
    M = zeros(ComplexF64, dim, dim)
    mc = _mask_msb(n, c)
    mt = _mask_msb(n, t)
    @inbounds for b in UInt64(0):UInt64(dim - 1)
        b2 = ((b & mc) != 0) ? (b ⊻ mt) : b
        M[Int(b2)+1, Int(b)+1] = 1.0 + 0im
    end
    return M
end

# --------------------------------------------
# Dense statevector-kernel approach (no 2^n×2^n operators)
# --------------------------------------------

@inline _dense_dim(n::Int) = 1 << n

@inline function dense_zero_state(n::Int)
    ψ = zeros(ComplexF64, _dense_dim(n))
    ψ[1] = 1.0 + 0im
    return ψ
end

@inline function dense_apply_1q!(ψ::Vector{ComplexF64}, n::Int, i::Int, U::AbstractMatrix{ComplexF64})
    dim = length(ψ)
    stride = 1 << (n - i)   # MSB convention
    block = stride << 1
    @inbounds for base in 0:block:(dim-1)
        for off in 0:(stride-1)
            i0 = base + off + 1
            i1 = i0 + stride
            a0 = ψ[i0]
            a1 = ψ[i1]
            ψ[i0] = U[1, 1] * a0 + U[1, 2] * a1
            ψ[i1] = U[2, 1] * a0 + U[2, 2] * a1
        end
    end
    return ψ
end

@inline function dense_apply_cnot!(ψ::Vector{ComplexF64}, n::Int, c::Int, t::Int)
    dim = length(ψ)
    mc = UInt64(1) << (n - c)
    stride = 1 << (n - t)
    block = stride << 1
    @inbounds for base in 0:block:(dim-1)
        for off in 0:(stride-1)
            b0 = UInt64(base + off)
            if (b0 & mc) != 0
                i0 = Int(b0) + 1
                i1 = i0 + stride
                ψ[i0], ψ[i1] = ψ[i1], ψ[i0]
            end
        end
    end
    return ψ
end

@inline function dense_apply_swap!(ψ::Vector{ComplexF64}, n::Int, i::Int, j::Int)
    mi = UInt64(1) << (n - i)
    mj = UInt64(1) << (n - j)
    dim = UInt64(length(ψ))
    @inbounds for b in UInt64(0):UInt64(dim - 1)
        bi = (b & mi) != 0
        bj = (b & mj) != 0
        if bi != bj
            b2 = b ⊻ mi ⊻ mj
            # swap once (only for b < b2)
            if b < b2
                i0 = Int(b) + 1
                i1 = Int(b2) + 1
                ψ[i0], ψ[i1] = ψ[i1], ψ[i0]
            end
        end
    end
    return ψ
end

@inline function dense_apply_ccx!(ψ::Vector{ComplexF64}, n::Int, c1::Int, c2::Int, t::Int)
    m1 = UInt64(1) << (n - c1)
    m2 = UInt64(1) << (n - c2)
    mt = UInt64(1) << (n - t)
    dim = UInt64(length(ψ))
    @inbounds for b in UInt64(0):UInt64(dim - 1)
        if (b & m1) != 0 && (b & m2) != 0
            b2 = b ⊻ mt
            if b < b2
                i0 = Int(b) + 1
                i1 = Int(b2) + 1
                ψ[i0], ψ[i1] = ψ[i1], ψ[i0]
            end
        end
    end
    return ψ
end

# --------------------------------------------
# Sparse-matrix linear algebra baseline (SparseArrays)
# --------------------------------------------

function sparse_single_qubit_op(n::Int, i::Int, gate::AbstractMatrix{ComplexF64})
    mats = Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, n)
    @inbounds for q in 1:n
        mats[q] = sparse(q == i ? gate : I2)
    end
    out = mats[1]
    @inbounds for j in 2:n
        out = kron(out, mats[j])
    end
    return out
end

function sparse_cnot_op(n::Int, c::Int, t::Int)
    dim = 1 << n
    mc = _mask_msb(n, c)
    mt = _mask_msb(n, t)
    rows = Vector{Int}(undef, dim)
    cols = Vector{Int}(undef, dim)
    vals = Vector{ComplexF64}(undef, dim)
    @inbounds for (k, b) in enumerate(UInt64(0):UInt64(dim - 1))
        b2 = ((b & mc) != 0) ? (b ⊻ mt) : b
        rows[k] = Int(b2) + 1
        cols[k] = Int(b) + 1
        vals[k] = 1.0 + 0im
    end
    return sparse(rows, cols, vals, dim, dim)
end

function sparse_swap_op(n::Int, i::Int, j::Int)
    dim = 1 << n
    mi = _mask_msb(n, i)
    mj = _mask_msb(n, j)

    rows = Vector{Int}(undef, dim)
    cols = Vector{Int}(undef, dim)
    vals = Vector{ComplexF64}(undef, dim)

    @inbounds for (k, b) in enumerate(UInt64(0):UInt64(dim - 1))
        bi = (b & mi) != 0
        bj = (b & mj) != 0
        b2 = (bi != bj) ? (b ⊻ mi ⊻ mj) : b
        rows[k] = Int(b2) + 1
        cols[k] = Int(b) + 1
        vals[k] = 1.0 + 0im
    end

    return sparse(rows, cols, vals, dim, dim)
end

function sparse_ccx_op(n::Int, c1::Int, c2::Int, t::Int)
    dim = 1 << n
    m1 = _mask_msb(n, c1)
    m2 = _mask_msb(n, c2)
    mt = _mask_msb(n, t)

    rows = Vector{Int}(undef, dim)
    cols = Vector{Int}(undef, dim)
    vals = Vector{ComplexF64}(undef, dim)

    @inbounds for (k, b) in enumerate(UInt64(0):UInt64(dim - 1))
        b2 = ((b & m1) != 0 && (b & m2) != 0) ? (b ⊻ mt) : b
        rows[k] = Int(b2) + 1
        cols[k] = Int(b) + 1
        vals[k] = 1.0 + 0im
    end

    return sparse(rows, cols, vals, dim, dim)
end

# --------------------------------------------
# Dirac <-> dense conversion + correctness
# --------------------------------------------

function dirac_to_dense(ψ::State)
    dim = 1 << ψ.n
    v = zeros(ComplexF64, dim)
    @inbounds for (b, a) in ψ.amps
        v[Int(b)+1] = a
    end
    return v
end

function assert_close(vref::Vector{ComplexF64}, v::Vector{ComplexF64}; tol=1e-10)
    err = norm(vref - v)
    err <= tol || error("Mismatch: ‖ref - got‖ = $err > $tol")
    return err
end

# --------------------------------------------
# Mode runners (same circuit family across baselines)
# --------------------------------------------

function dirac_run(mode::Symbol, n::Int; depth::Int=DEFAULT_DEPTH, seed::Int=DEFAULT_SEED)
    if mode === :ghz_sparse
        ψ = H(Ket(0, n), 1)
        @inbounds for t in 2:n
            ψ = CX(ψ, 1, t)
        end
        ψ = H(ψ, 3)
        @inbounds for i in 1:n
            ψ = Y(ψ, i)
        end
        return ψ

    elseif mode === :dense_allH
        ψ = State(Ket(0, n))
        @inbounds for i in 1:n
            ψ = H(ψ, i)
        end
        return ψ

    elseif mode === :random_clifford
        rng = Random.Xoshiro(seed)
        ψ = State(Ket(0, n))
        @inbounds for _ in 1:depth
            i = rand(rng, 1:n)
            g = rand(rng, 1:4)
            ψ = (g == 1 ? H(ψ, i) : g == 2 ? X(ψ, i) : g == 3 ? Z(ψ, i) : Y(ψ, i))
            a = rand(rng, 1:n)
            b = rand(rng, 1:n)
            a == b && continue
            if rand(rng, Bool)
                ψ = CX(ψ, a, b)
            else
                ψ = SWAP(ψ, a, b)
            end
        end
        return ψ

    elseif mode === :toffoli_chain
        ψ = State(Ket(0, n))
        ψ = H(ψ, 1)
        @inbounds for k in 1:max(1, n - 2)
            ψ = CCX(ψ, 1, 2, min(n, 2 + k))
        end
        ψ = SWAP(ψ, 1, n)
        return ψ

    else
        error("Unknown mode: $mode")
    end
end

function dense_run_vector(mode::Symbol, n::Int; depth::Int=DEFAULT_DEPTH, seed::Int=DEFAULT_SEED)
    ψ = dense_zero_state(n)

    if mode === :ghz_sparse
        dense_apply_1q!(ψ, n, 1, H2)
        @inbounds for t in 2:n
            dense_apply_cnot!(ψ, n, 1, t)
        end
        dense_apply_1q!(ψ, n, 3, H2)
        @inbounds for i in 1:n
            dense_apply_1q!(ψ, n, i, Y2)
        end
        return ψ

    elseif mode === :dense_allH
        @inbounds for i in 1:n
            dense_apply_1q!(ψ, n, i, H2)
        end
        return ψ

    elseif mode === :random_clifford
        rng = Random.Xoshiro(seed)
        @inbounds for _ in 1:depth
            i = rand(rng, 1:n)
            g = rand(rng, 1:4)
            dense_apply_1q!(ψ, n, i, g == 1 ? H2 : g == 2 ? X2 : g == 3 ? Z2 : Y2)
            a = rand(rng, 1:n)
            b = rand(rng, 1:n)
            a == b && continue
            if rand(rng, Bool)
                dense_apply_cnot!(ψ, n, a, b)
            else
                dense_apply_swap!(ψ, n, a, b)
            end
        end
        return ψ

    elseif mode === :toffoli_chain
        dense_apply_1q!(ψ, n, 1, H2)
        @inbounds for k in 1:max(1, n - 2)
            dense_apply_ccx!(ψ, n, 1, 2, min(n, 2 + k))
        end
        dense_apply_swap!(ψ, n, 1, n)
        return ψ

    else
        error("Unknown mode: $mode")
    end
end

function sparse_la_run(mode::Symbol, n::Int; depth::Int=DEFAULT_DEPTH, seed::Int=DEFAULT_SEED)
    dim = 1 << n
    v = spzeros(ComplexF64, dim)
    v[1] = 1.0 + 0im

    if mode === :ghz_sparse
        v = sparse_single_qubit_op(n, 1, H2) * v
        @inbounds for t in 2:n
            v = sparse_cnot_op(n, 1, t) * v
        end
        v = sparse_single_qubit_op(n, 3, H2) * v
        @inbounds for i in 1:n
            v = sparse_single_qubit_op(n, i, Y2) * v
        end
        return Vector(v)

    elseif mode === :dense_allH
        @inbounds for i in 1:n
            v = sparse_single_qubit_op(n, i, H2) * v
        end
        return Vector(v)

    elseif mode === :random_clifford
        rng = Random.Xoshiro(seed)
        @inbounds for _ in 1:depth
            i = rand(rng, 1:n)
            g = rand(rng, 1:4)
            gate = (g == 1 ? H2 : g == 2 ? X2 : g == 3 ? Z2 : Y2)
            v = sparse_single_qubit_op(n, i, gate) * v

            a = rand(rng, 1:n)
            b = rand(rng, 1:n)
            a == b && continue

            if rand(rng, Bool)
                v = sparse_cnot_op(n, a, b) * v
            else
                v = sparse_swap_op(n, a, b) * v
            end
        end
        return Vector(v)

    elseif mode === :toffoli_chain
        v = sparse_single_qubit_op(n, 1, H2) * v
        @inbounds for k in 1:max(1, n - 2)
            v = sparse_ccx_op(n, 1, 2, min(n, 2 + k)) * v
        end
        v = sparse_swap_op(n, 1, n) * v
        return Vector(v)

    else
        error("Unknown mode: $mode")
    end
end

# --------------------------------------------
# Timing harness
# --------------------------------------------

function bench_avg(f; reps::Int=DEFAULT_REPS)
    GC.gc()
    t = 0.0
    bytes = 0
    for _ in 1:reps
        r = @timed f()
        t += r.time
        bytes += r.bytes
    end
    return (time_s=t / reps, bytes=bytes / reps)
end

function run_mode(mode::Symbol; n::Int=DEFAULT_N, reps::Int=DEFAULT_REPS, depth::Int=DEFAULT_DEPTH, seed::Int=DEFAULT_SEED)
    # Warmup compile
    dense_run_vector(mode, n; depth=depth, seed=seed)
    dirac_run(mode, n; depth=depth, seed=seed)
    sparse_la_run(mode, n; depth=depth, seed=seed)

    # Correctness: Dirac vs dense-kernel, and sparse-LA vs dense-kernel
    vref = dense_run_vector(mode, n; depth=depth, seed=seed)
    vdir = dirac_to_dense(dirac_run(mode, n; depth=depth, seed=seed))
    vsp = sparse_la_run(mode, n; depth=depth, seed=seed)
    err_dir = assert_close(vref, vdir)
    err_sp = assert_close(vref, vsp)

    # Timings
    dense_vec = bench_avg(() -> dense_run_vector(mode, n; depth=depth, seed=seed); reps=reps)
    dirac_t = bench_avg(() -> dirac_run(mode, n; depth=depth, seed=seed); reps=reps)
    sparse_t = bench_avg(() -> sparse_la_run(mode, n; depth=depth, seed=seed); reps=reps)

    println("\n== mode=", mode, " | n=", n, " | reps=", reps, " | depth=", depth, " | seed=", seed, " ==")
    println("correctness: ‖dense - dirac‖=", err_dir, " | ‖dense - sparseLA‖=", err_sp)
    println("dense kernels: avg time=", dense_vec.time_s * 1e3, " ms | alloc=", dense_vec.bytes / 1024, " KiB")
    println("Dirac sparse:  avg time=", dirac_t.time_s * 1e3, " ms | alloc=", dirac_t.bytes / 1024, " KiB")
    println("sparse LA:     avg time=", sparse_t.time_s * 1e3, " ms | alloc=", sparse_t.bytes / 1024, " KiB")
end

function main(; n::Int=DEFAULT_N, reps::Int=DEFAULT_REPS, depth::Int=DEFAULT_DEPTH, seed::Int=DEFAULT_SEED)
    println("Benchmark: dense kernels vs sparse LA vs Dirac")
    println("Julia: ", VERSION)

    # Keep the “matrix cached / rebuild” section if you still want it; the kernel baseline is the main reference.
    for mode in (:ghz_sparse, :random_clifford, :dense_allH, :toffoli_chain)
        run_mode(mode; n=n, reps=reps, depth=depth, seed=seed)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end


