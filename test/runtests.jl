using Test
using Dirac

# ============================================
# Dirac.jl Comprehensive Test Suite
#
# Philosophy:
#   - Test each feature's success path
#   - Test edge cases and error conditions
#   - Avoid redundant checks
#   - Ensure sparse behavior is correct
#
# ============================================


# ============================================
# 1. Ket Construction + Validation
# ============================================

@testset "Ket Construction" begin
    # Valid constructions
    @test Ket() == Ket(0, 1)
    @test Ket("010") == Ket(2, 3)
    @test Ket("1", 5) == Ket(1, 5)
    @test Ket(0b101, 3) == Ket("101")

    # Edge cases
    @test Ket("0") == Ket(0, 1)
    @test Ket("1111111") == Ket(127, 7)

    # Error conditions
    @test_throws KetError Ket(10, 3)      # state > 2^n - 1
    @test_throws KetError Ket("102")      # invalid bit char
    @test_throws KetError Ket("abc")      # non-binary string
    @test_throws KetError Ket(-1, 2)      # negative state
    @test_throws KetError Ket(-1)         # negative single-arg constructor
end


# ============================================
# 2. Ket Display + Equality
# ============================================

@testset "Ket Display & Equality" begin
    k1 = Ket("101")
    k2 = Ket(5, 3)

    @test k1 == k2
    @test string(k1) == "|101>"  # display notation

    # Different n means different kets
    @test Ket(1, 2) != Ket(1, 3)
end


# ============================================
# 3. Bit Manipulation Helpers
# ============================================

@testset "Bit Helpers" begin
    k = Ket("1010")

    # mask
    @test mask(k, 1) == 0b1000
    @test mask(k, 4) == 0b0001
    @test mask(4, 2) == 0b0100

    # flipbit
    @test flipbit(k, 2) == Ket("1110")
    @test flipbit(k, 3) == Ket("1000")
    @test flipbit(0b1010, 4, 1) == 0b0010
end


# ============================================
# 4. (Tensor) Product (Ket × Ket)
# ============================================

@testset "Tensor(Ket,Ket)" begin
    @test Ket("0") ⊗ Ket("1") == Ket("01")
    @test tensor(Ket("10"), Ket("11")) == Ket("1011")
    @test Ket("111") ⊗ Ket("000") == Ket("111000")

    # Single qubit edge case
    @test Ket("1") ⊗ Ket("0") == Ket("10")
end


# ============================================
# 5. State Construction + Promotion
# ============================================

@testset "State Construction" begin
    # From Ket
    ψ = State(Ket("10"))
    @test ψ["10"] == 1 + 0im
    @test length(ψ.amps) == 1

    # Identity promotion
    ϕ = State(ψ)
    @test ϕ === ψ

    # Empty dict initialization
    s = State(Dict{UInt64,ComplexF64}(), 3)
    @test length(s.amps) == 0
    @test s.n == 3
end


# ============================================
# 6. State Indexing (Multiple Modes)
# ============================================

@testset "State Indexing" begin
    ψ = Ket("00") + Ket("11")

    # String indexing
    @test ψ["00"] == 1 + 0im
    @test ψ["01"] == 0 + 0im
    @test ψ["11"] == 1 + 0im

    # Ket indexing (distinct path from string)
    @test ψ[Ket("10")] == 0 + 0im

    # Integer basis indexing (distinct path from ket/string)
    @test ψ[UInt64(3)] == 1 + 0im

    # Dense ordering (1-based)
    @test ψ[1] == 1 + 0im  # |00⟩
    @test ψ[4] == 1 + 0im  # |11⟩
end


# ============================================
# 7. State Mutation + Zero Deletion
# ============================================

@testset "State Mutation & Zero Cleanup" begin
    ψ = State(Ket("0"))

    # Insert new amplitude
    ψ["1"] = 0.5 + 0.3im
    @test ψ["1"] == 0.5 + 0.3im

    # Exact zero deletes immediately
    ψ["1"] = 0.0
    @test ψ["1"] == 0 + 0im
    @test !(UInt64(1) in keys(ψ.amps))

    # Overwrite existing
    ψ["0"] = -1.0
    @test ψ["0"] == -1.0 + 0im
end


# ============================================
# 8. State Arithmetic (Addition)
# ============================================

@testset "State Addition" begin
    ψ = Ket("0") + Ket("1")
    ϕ = 2 * Ket("0")

    result = ψ + ϕ
    @test result["0"] == 3 + 0im
    @test result["1"] == 1 + 0im

    # Cancellation creates exact zero (auto-deleted)
    result2 = ψ - Ket("1")
    @test result2["1"] == 0 + 0im
    @test !(UInt64(1) in keys(result2.amps))

    # Dimension mismatch error
    @test_throws KetError Ket("0") + Ket("00")
end


# ============================================
# 9. State Arithmetic (Subtraction)
# ============================================

@testset "State Subtraction" begin
    ψ = Ket("0") + Ket("1")
    ϕ = Ket("0")

    result = ψ - ϕ
    @test result["0"] == 0 + 0im
    @test result["1"] == 1 + 0im
    @test !(UInt64(0) in keys(result.amps))

    # Dimension mismatch
    @test_throws KetError Ket("00") - Ket("0")
end


# ============================================
# 10. Scalar Multiplication
# ============================================

@testset "Scalar Multiplication" begin
    ψ = Ket("0") + Ket("1")

    # Real scalar
    result = 2 * ψ
    @test result["0"] == 2 + 0im

    # Complex scalar
    result2 = im * ψ
    @test result2["1"] == im

    # Zero scalar (optimization)
    result3 = 0 * ψ
    @test length(result3.amps) == 0

    # Unity scalar (optimization)
    result4 = 1 * ψ
    @test result4["1"] == 1 + 0im

    # Right multiplication
    result5 = ψ * 3
    @test result5["0"] == 3 + 0im
end


# ============================================
# 11. Inner Product
# ============================================

@testset "Inner Product" begin
    ψ = normalize(Ket("0") + Ket("1"))
    ϕ = State(Ket("0"))

    @test inner(ψ, ϕ) ≈ 1 / sqrt(2)
    @test inner(Ket("0"), Ket("1")) == 0 + 0im  # orthogonal
    @test inner(ψ, ψ) ≈ 1.0                     # self

    # Dimension mismatch
    @test_throws KetError inner(Ket("0"), Ket("00"))
end


# ============================================
# 12. Normalization
# ============================================

@testset "Normalization" begin
    # normalize (non-mutating)
    ψ = Ket("0") + Ket("1")
    ψ_norm = normalize(ψ)

    @test ψ_norm["0"] ≈ 1 / sqrt(2)
    @test ψ["0"] == 1 + 0im  # Original unchanged

    # normalize! (mutating)
    ϕ = Ket("0") + Ket("1")
    normalize!(ϕ)
    @test sum(abs2(a) for a in values(ϕ.amps)) ≈ 1.0

    # Zero state error
    zero_state = State(Dict{UInt64,ComplexF64}(), 2)
    @test_throws KetError normalize(zero_state)
end


# ============================================
# 13. Manual Cleanup (Floating-Point Noise)
# ============================================

@testset "Manual Cleanup" begin
    ψ = State(Dict{UInt64,ComplexF64}(
            UInt64(0) => 1.0,
            UInt64(1) => 1e-15,
            UInt64(2) => 1e-13
        ), 2)

    cleanup!(ψ, tol=1e-14)

    @test ψ[UInt64(0)] == 1.0
    @test !(UInt64(1) in keys(ψ.amps))  # removed
    @test ψ[UInt64(2)] ≈ 1e-13          # kept
end


# ============================================
# 14. Tensor Product (State × State)
# ============================================

@testset "Tensor(State,State)" begin
    ψ = Ket("0") + Ket("1")
    ϕ = Ket("00")

    out = tensor(ψ, ϕ)

    @test out["000"] == 1 + 0im
    @test out.n == 3

    # More complex case
    ψ2 = normalize(Ket("0") + Ket("1"))
    ϕ2 = normalize(Ket("0") - Ket("1"))

    result = ψ2 ⊗ ϕ2
    @test result.n == 2
    @test abs(result["00"]) ≈ 0.5
end


# ============================================
# 15. Single-Qubit Gates (X, Y, Z)
# ============================================

@testset "Single-Qubit Pauli Gates" begin
    # X (bit flip)
    @test X(Ket("0"), 1) == State(Ket("1"))
    @test X(Ket("00"), 2)["01"] == 1 + 0im

    # Z (phase flip)
    @test Z(Ket("1"), 1)["1"] == -1 + 0im

    # Y (combined flip + phase)
    @test Y(Ket("0"), 1)["1"] == im
end


# ============================================
# 16. Hadamard Gate
# ============================================

@testset "Hadamard Gate" begin
    # H on |0⟩
    ψ = H(Ket("0"), 1)
    @test ψ["0"] ≈ 1 / sqrt(2)

    # H on |1⟩
    ϕ = H(Ket("1"), 1)
    @test ϕ["1"] ≈ -1 / sqrt(2)

    # H on multi-qubit (specific qubit)
    χ = H(Ket("10"), 2)
    @test χ["11"] ≈ 1 / sqrt(2)

    # H on all qubits
    ψ_all = H(Ket("00"))
    @test length(ψ_all.amps) == 4  # Uniform superposition
end


# ============================================
# 17. Gate Linearity
# ============================================

@testset "Gate Linearity" begin
    ψ = Ket("0") + Ket("1")

    # H is linear
    lhs = H(ψ, 1)
    rhs = H(Ket("0"), 1) + H(Ket("1"), 1)
    @test lhs["0"] ≈ rhs["0"]
    @test lhs["1"] ≈ rhs["1"]

    # X is linear
    lhs2 = X(ψ, 1)
    rhs2 = X(Ket("0"), 1) + X(Ket("1"), 1)
    @test lhs2["0"] ≈ rhs2["0"]
    @test lhs2["1"] ≈ rhs2["1"]
end


# ============================================
# 18. Controlled Gates (CX, CY, CZ)
# ============================================

@testset "Controlled Gates" begin
    # CX / CNOT (control on, target flips)
    @test CX(Ket("10"), 1, 2)["11"] == 1 + 0im
    @test CX(Ket("00"), 1, 2)["00"] == 1 + 0im  # Control off
    @test CNOT(Ket("10"), 1, 2)["11"] == 1 + 0im  # Alias

    # CZ (phase flip when both on)
    @test CZ(Ket("11"), 1, 2)["11"] == -1 + 0im
    @test CZ(Ket("10"), 1, 2)["10"] == 1 + 0im   # Only one on

    # CY (control-Y)
    @test CY(Ket("10"), 1, 2)["11"] == im
end


# ============================================
# 19. SWAP Gate
# ============================================

@testset "SWAP Gate" begin
    @test SWAP(Ket("01"), 1, 2)["10"] == 1 + 0im
    @test SWAP(Ket("00"), 1, 2)["00"] == 1 + 0im  # Same bits

    # Non-adjacent qubits
    @test SWAP(Ket("100"), 1, 3)["001"] == 1 + 0im
end


# ============================================
# 20. Toffoli Gate (CCX)
# ============================================

@testset "Toffoli / CCX" begin
    # Both controls on → flip target
    @test CCX(Ket("110"), 1, 2, 3)["111"] == 1 + 0im

    # One control off → no change
    @test CCX(Ket("010"), 1, 2, 3)["010"] == 1 + 0im

    # Alias
    @test Toffoli(Ket("110"), 1, 2, 3)["111"] == 1 + 0im
end


# ============================================
# 21. Bell State Creation
# ============================================

@testset "Bell State Creation" begin
    # |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
    ψ = H(Ket("00"), 1)
    bell = CX(ψ, 1, 2)

    @test bell["00"] ≈ 1 / sqrt(2)
    @test bell["11"] ≈ 1 / sqrt(2)
    @test bell["01"] ≈ 0
    @test bell["10"] ≈ 0
end


# ============================================
# 22. GHZ State (3-qubit entanglement)
# ============================================

@testset "GHZ State" begin
    # |GHZ⟩ = (|000⟩ + |111⟩) / √2
    ψ = H(Ket("000"), 1)
    ψ = CX(ψ, 1, 2)
    ghz = CX(ψ, 1, 3)

    @test ghz["000"] ≈ 1 / sqrt(2)
    @test ghz["111"] ≈ 1 / sqrt(2)
    @test length(ghz.amps) == 2  # Sparse!
end


# ============================================
# 23. Sparse Behavior Verification
# ============================================

@testset "Sparsity Preservation" begin
    # Large state space, few amplitudes
    ψ = Ket("0", 10) + Ket(1023, 10)  # 2^10 = 1024 basis states

    @test length(ψ.amps) == 2  # Only 2 stored

    # Gate preserves sparsity
    result = X(ψ, 1)
    @test length(result.amps) == 2

    # Hadamard increases sparsity
    result2 = H(ψ, 1)
    @test length(result2.amps) == 4
end


# ============================================
# 24. Dimension Mismatch Errors
# ============================================

@testset "Dimension Errors" begin
    ψ = State(Ket("0"))
    ϕ = State(Ket("00"))

    @test_throws KetError ψ + ϕ
    @test_throws KetError ψ - ϕ
    @test_throws KetError inner(ψ, ϕ)
end


# ============================================
# 25. Edge Case: Empty State Operations
# ============================================

@testset "Empty State Edge Cases" begin
    ψ = State(Dict{UInt64,ComplexF64}(), 2)

    # Operations on empty state
    @test length((ψ + ψ).amps) == 0
    @test length((2 * ψ).amps) == 0
    @test inner(ψ, ψ) == 0 + 0im

    # Cannot normalize zero state
    @test_throws KetError normalize(ψ)
end


println("\n✅ All Dirac.jl comprehensive tests passed.")
