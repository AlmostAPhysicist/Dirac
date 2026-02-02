__precompile__(true)

module Dirac

# Main module file.
# Loads the three core components:
#
#   - ket.jl   : basis kets |x>
#   - state.jl : sparse superpositions Σ αₓ|x>
#   - gates.jl : gate rewrite rules (X,Y,Z,H)

include("ket.jl")
include("state.jl")
include("gates.jl")

end
