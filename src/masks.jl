### masks.jl
##
# Sets of qubits, of fermions or of sites, the patches and supports of the sums among them, are masks with one bit per
# element, the element e at bit e - 1, of an integer type half as wide as that of the strings of PauliPropagation
# (`masktype`). The elements of a mask are numbered as qubits are, whatever they are.
##
###

# the powers of 3, the numbers of the strings with a letter X, Y or Z, γ, γ' or γγ', or z, c† or c on each element
const POW3 = [3^k for k in 0:39]

# the integer type of the masks of sets of `nqubits` qubits, which PauliPropagation gives two bits per qubit
masktype(nqubits::Integer) = getinttype(cld(nqubits, 2))

@inline bitof(::Type{T}, qubit::Integer) where {T<:Unsigned} = one(T) << (qubit - 1)

@inline qubitof(bit::Unsigned) = trailing_zeros(bit) + 1

@inline lowestbit(mask::T) where {T<:Unsigned} = mask & (~mask + one(T))
@inline highestbit(mask::T) where {T<:Unsigned} = one(T) << (8 * sizeof(T) - 1 - leading_zeros(mask))

# the elements strictly between the bits `low` and `high`, as a mask
@inline between(low::T, high::T) where {T<:Unsigned} = (high - one(T)) & ~((low << 1) - one(T))

maskof(::Type{T}, qubits) where {T<:Unsigned} = reduce(|, (bitof(T, qubit) for qubit in qubits); init=zero(T))

# the elements 1 to `nelements` as a mask
fullmask(::Type{T}, nelements::Integer) where {T<:Unsigned} = ~zero(T) >> (8 * sizeof(T) - nelements)

# the elements of `qubits` picked by the bits of `subset`, bit j - 1 for the j-th, as a mask
subsetmask(::Type{T}, qubits::Vector{Int}, subset::Integer) where {T} =
    maskof(T, (qubit for (j, qubit) in enumerate(qubits) if (subset >> (j - 1)) & 1 == 1))

# The bits of a mask one at a time, from the lowest, each as a mask of its own.
struct EachBit{T<:Unsigned}
    mask::T
end

eachbit(mask::Unsigned) = EachBit(mask)

Base.length(bits::EachBit) = count_ones(bits.mask)
Base.eltype(::Type{EachBit{T}}) where {T} = T

@inline function Base.iterate(bits::EachBit{T}, rest::T=bits.mask) where {T}
    if rest == 0
        return nothing
    end

    lowest = lowestbit(rest)
    return lowest, rest & ~lowest
end

# the elements of a mask in increasing order
qubitsof(mask::Unsigned) = [qubitof(bit) for bit in eachbit(mask)]

# the subsets of a mask, the mask itself first and the empty set last
function eachsubset(mask::T) where {T<:Unsigned}
    subsets = T[]
    subset = mask
    while true
        push!(subsets, subset)
        if subset == 0
            break
        end
        subset = (subset - one(T)) & mask
    end
    return subsets
end
