### paulis.jl
##
# The Pauli sum and its patches. A patch is a set of qubits whose strings the sum holds, every one with a letter X, Y
# or Z on each of its qubits. The patches are closed under taking subsets, sorted by size and then by mask, and the
# first is the empty patch, whose one string is the identity. Every patch keeps its 3^w coefficients in a vector of its
# own, its patch vector: the string with the letter L_j on the j-th qubit q_1 < … < q_w of the patch at the offset
# Σ_j (L_j - 1) 3^(j - 1) from the start of the patch vector, with the letters coded as in PauliPropagation, X, Y and Z
# as 1, 2 and 3.
##
###

"""
    PatchworkPauliSum([CT,] nqubits, topology, ℓ)
    PatchworkPauliSum([CT,] nqubits, patches; topology=nothing)

A Pauli sum on `nqubits` qubits that holds every Pauli string whose qubits lie in one of its patches, all coefficients
zero. Given a topology, a list of pairs of qubits numbered from 1, and the expansion order ℓ, the patches are the
connected sets of at most ℓ qubits of its graph; given `patches`, collections of qubits, they are those and all their
subsets. A patch of w qubits holds its 3^w strings with a letter X, Y or Z on each of them. The coefficients are of
type `CT`, Float64 by default; the arithmetic of propagation is done in Float64.

The sum keeps its topology, on whose graph `propagate!` closes a state and the sampler chooses its contexts by
default. A sum of patches given as a list has none unless it is given as `topology`.

The sum is a Pauli sum of PauliPropagation (see sums/storage.jl): its strings and coefficients are read and changed
with `getcoeff`, `set!`, `add!`, iteration and the other functions on Pauli sums, and a string outside the patches has
coefficient zero and cannot be given another. A state is held by the expectation values ⟨P⟩ of its strings, the
coefficients of 2^n ρ, so that the identity has coefficient 1 and ⟨O⟩ = `scalarproduct(psum, O)` for an operator O,
as for states in PauliPropagation; `zerostate!` sets the sum to |0…0⟩.
"""
struct PatchworkPauliSum{T<:Unsigned,TT<:Unsigned,CT<:AbstractFloat} <: PauliPropagation.AbstractPauliSum
    nqubits::Int
    # the patches as masks of their qubits, of type T, and their patch vectors; the strings are integers of type TT
    cover::Patches{T}
    blocks::Vector{Vector{CT}}
    # the pairs of the topology, or nothing for a sum without one
    topology::Union{Nothing,Vector{Tuple{Int,Int}}}
end

PatchworkPauliSum(nqubits::Integer, args...; kwargs...) = PatchworkPauliSum(Float64, nqubits, args...; kwargs...)

PatchworkPauliSum(::Type{CT}, nqubits::Integer, topology, ℓ::Integer) where {CT} =
    PatchworkPauliSum(CT, nqubits, connectedpatches(topology, ℓ; nqubits); topology)

function PatchworkPauliSum(::Type{CT}, nqubits::Integer, patches; topology=nothing) where {CT}
    T = masktype(nqubits)
    TT = getinttype(nqubits)
    cover = Patches(T, nqubits, patches; noun="qubits")
    blocks = [zeros(CT, 3^count_ones(patch)) for patch in cover.patches]
    if topology !== nothing
        topology = [(Int(qubit1), Int(qubit2)) for (qubit1, qubit2) in checkelements(nqubits, topology, "qubits")]
    end
    return PatchworkPauliSum{T,TT,CT}(Int(nqubits), cover, blocks, topology)
end

nqubits(psum::PatchworkPauliSum) = psum.nqubits
nelements(psum::PatchworkPauliSum) = psum.nqubits
coefftype(::PatchworkPauliSum{T,TT,CT}) where {T,TT,CT} = CT

# the strings of the sum as its storage reads them (sums/storage.jl): their integer type, those of a patch vector in
# order, the place of one in its patch vector, the places of all of them, a sum with other patch vectors, and the
# weight of the strings of a patch
stringtype(::PatchworkPauliSum{T,TT}) where {T,TT} = TT
PauliPropagation.paulitype(::PatchworkPauliSum{T,TT}) where {T,TT} = TT
patchterms(psum::PatchworkPauliSum, patch_index::Int) = patchterms(stringtype(psum), psum.cover.patches[patch_index])
placeof(::PatchworkPauliSum, patch::T, term) where {T} = letteroffset(patch, term, patch) + 1
layoutof(psum::PatchworkPauliSum) = (PatchworkPauliSum, psum.nqubits, psum.cover.patches)
withblocks(psum::PatchworkPauliSum{T,TT}, blocks::Vector{Vector{CT}}) where {T,TT,CT} =
    PatchworkPauliSum{T,TT,CT}(psum.nqubits, psum.cover, blocks, psum.topology)
patchweight(psum::PatchworkPauliSum, patch_index::Int) = count_ones(psum.cover.patches[patch_index])

# the strings of the patch vector of `patch` in order, as integers of type TT
function patchterms(::Type{TT}, patch::Unsigned) where {TT}
    qubits = qubitsof(patch)
    return (stringat(TT, qubits, offset) for offset in 0:3^length(qubits)-1)
end

function Base.show(io::IO, psum::PatchworkPauliSum{T,TT,CT}) where {T,TT,CT}
    print(io, "PatchworkPauliSum(nqubits: ", psum.nqubits, ", ", length(psum.cover.patches), " patches, ", length(psum),
        " Pauli strings, ", CT, ")")
end

# the error of a string outside the patches
outsidemessage(psum::PatchworkPauliSum, term) =
    "the qubits of $(inttostring(term, psum.nqubits)) are not a patch of the sum"

"""
    zerostate!(psum::PatchworkPauliSum)

Sets the sum to the state |0…0⟩: coefficient 1 on the identity and on every string of Z alone, 0 on the others.
"""
function zerostate!(psum::PatchworkPauliSum)
    for block in psum.blocks
        # the string with Z on every qubit of the patch is the last of its patch vector
        fill!(block, 0)
        block[end] = 1
    end
    return psum
end


## Overlaps

# Two sums with the same patches multiply their patch vectors; any other is looked up string by string.
function PauliPropagation.scalarproduct(psum1::PatchworkPauliSum, psum2::PatchworkPauliSum)
    if !samelayout(psum1, psum2)
        return invoke(PauliPropagation.scalarproduct, Tuple{AbstractPauliSum,AbstractPauliSum}, psum1, psum2)
    end
    return blockproduct(psum1, psum2)
end

"""
    overlapwithzero(psum::PatchworkPauliSum)

The sum of the coefficients of the identity and of the strings of Z alone, which is ⟨0…0|O|0…0⟩ for an operator O.
"""
function overlapwithzero(psum::PatchworkPauliSum)
    # the string with Z on every qubit of a patch is the last of its patch vector, the identity that of the empty patch
    return sum(block -> Float64(block[end]), psum.blocks)
end

"""
    overlapwithplus(psum::PatchworkPauliSum)

The sum of the coefficients of the identity and of the strings of X alone, which is ⟨+…+|O|+…+⟩ for an operator O.
"""
function PauliPropagation.overlapwithplus(psum::PatchworkPauliSum)
    # the string with X on every qubit of a patch is the first of its patch vector
    return sum(block -> Float64(block[1]), psum.blocks)
end

"""
    overlapwithcomputational(psum::PatchworkPauliSum, onebitinds)

⟨x|O|x⟩ for the computational basis state |x⟩ with ones on the qubits `onebitinds`: the coefficients of the identity
and of the strings of Z alone, each with the sign (-1) to the number of its qubits among `onebitinds`.
"""
function PauliPropagation.overlapwithcomputational(psum::PatchworkPauliSum{T}, onebitinds) where {T}
    ones = maskof(T, onebitinds)
    total = 0.0
    for (patch, block) in zip(psum.cover.patches, psum.blocks)
        sign = iseven(count_ones(patch & ones)) ? 1.0 : -1.0
        total += sign * block[end]
    end
    return total
end
