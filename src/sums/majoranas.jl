### majoranas.jl
##
# The sum in the Majorana basis and its patches. A sum holds a state, or an operator, of sites of fermions by the
# expectation values, or the coefficients, of the even Majorana strings on every patch of fermions of its clusters of
# sites, each patch with its strings in a patch vector in the even layout (basis/majoranas.jl). It is a Majorana sum of
# MajoranaPropagation (sums/storage.jl), whose coefficients it gives and takes in the phase of MajoranaPropagation.
##
###

"""
    PatchworkMajoranaSum([F,] nsites, bonds, ℓ; spinful=false)
    PatchworkMajoranaSum([F,] nsites, clusters; spinful=false)

A sum on `nsites` sites of fermions, numbered from 1 as in MajoranaPropagation, holding the Majorana strings of even
weight on every set of fermions of its clusters of sites, all coefficients zero. Given `bonds`, pairs of sites, and
the expansion order ℓ, the clusters are the connected sets of at most ℓ sites of their graph; given `clusters`,
collections of sites, they are those. With `spinful`, every site carries an up and a down fermion, 2i - 1 and 2i for
site i as in MajoranaPropagation; otherwise a site is one fermion. The coefficients are of the floating-point type
`F`, Float64 by default: a state by the expectation values ⟨M⟩, the identity 1, or an operator by its coefficients.
It propagates through any gate of MajoranaPropagation in either picture, truncating the strings that leave its
patches or closing them with a closure of one's own.

The sum is a Majorana sum of MajoranaPropagation: its strings and coefficients are read and changed with `getcoeff`,
`set!` and `add!`, by integer or `MajoranaString`, iteration and the other functions on Majorana sums, with the
coefficients of MajoranaPropagation; a string the sum does not hold has coefficient zero and cannot be given another.
⟨O⟩ for a `MajoranaSum` O is `scalarproduct(msum, O)`. `productstate!` sets the sum to a product state of blocks of
fermions, `fockstate!` to a Fock state. A state that conserves the number of particles of either spin is held in
fewer numbers by a `PatchworkDiracSum`.
"""
struct PatchworkMajoranaSum{T<:Unsigned,TT<:Unsigned,CT<:AbstractFloat} <: AbstractMajoranaSum
    nsites::Int
    spinful::Bool
    # the patches as masks of their fermions, of type T, and their patch vectors; the strings are integers of type TT
    cover::Patches{T}
    blocks::Vector{Vector{CT}}
end

PatchworkMajoranaSum(nsites::Integer, args...; kwargs...) = PatchworkMajoranaSum(Float64, nsites, args...; kwargs...)

PatchworkMajoranaSum(::Type{F}, nsites::Integer, bonds, ℓ::Integer; kwargs...) where {F<:AbstractFloat} =
    PatchworkMajoranaSum(F, nsites, connectedpatches(bonds, ℓ; nqubits=nsites); kwargs...)

function PatchworkMajoranaSum(::Type{F}, nsites::Integer, clusters; spinful::Bool=false) where {F<:AbstractFloat}
    checkelements(nsites, clusters, "sites")
    nfermions = spinful ? 2nsites : nsites
    T = masktype(nfermions)
    TT = getinttype(nfermions)
    cover = Patches(T, nfermions, [clusterfermions(spinful, cluster) for cluster in clusters]; noun="fermions")
    blocks = [zeros(F, evencount(patch)) for patch in cover.patches]
    return PatchworkMajoranaSum{T,TT,F}(Int(nsites), spinful, cover, blocks)
end

# the fermions of a cluster of sites, numbered as in MajoranaPropagation
function clusterfermions(spinful::Bool, cluster)
    if spinful
        return [fermion for site in cluster for fermion in (2site - 1, 2site)]
    end
    return collect(cluster)
end

PropagationBase.nsites(msum::PatchworkMajoranaSum) = msum.nsites
MajoranaPropagation.is_spinful(msum::PatchworkMajoranaSum) = msum.spinful
nelements(msum::PatchworkMajoranaSum) = nfermions(msum)
coefftype(::PatchworkMajoranaSum{T,TT,CT}) where {T,TT,CT} = CT

# the strings of the sum as its storage reads them (sums/storage.jl): their integer type, those of a patch vector in
# order and the one at an index, the place of one in its patch vector, the places of all of them, a sum with other
# patch vectors, and the coefficients of MajoranaPropagation, s c for the stored c with the sign s of
# `conventionsign`, which is its own inverse
stringtype(::PatchworkMajoranaSum{T,TT}) where {T,TT} = TT
patchterms(msum::PatchworkMajoranaSum, patch_index::Int) =
    patchstrings(stringtype(msum), msum.cover.patches[patch_index])
termat(msum::PatchworkMajoranaSum, patch_index::Int, index::Int) =
    evenstringat(stringtype(msum), msum.cover.patches[patch_index], index - 1)
layoutof(msum::PatchworkMajoranaSum) = (PatchworkMajoranaSum, msum.nsites, msum.spinful, msum.cover.patches)
withblocks(msum::PatchworkMajoranaSum{T,TT}, blocks::Vector{Vector{CT}}) where {T,TT,CT} =
    PatchworkMajoranaSum{T,TT,CT}(msum.nsites, msum.spinful, msum.cover, blocks)
interfacecoeff(::PatchworkMajoranaSum, term, coeff) = conventionsign(term) * coeff
plaincoefficients(::PatchworkMajoranaSum) = false

# the place of the string `term` in the patch vector of `patch`, zero for a string of odd weight, which no patch holds
function placeof(::PatchworkMajoranaSum, patch::T, term) where {T}
    if isodd(count_ones(term))
        return 0
    end
    return stringoffset(patch, term) + 1
end

function Base.show(io::IO, msum::PatchworkMajoranaSum{T,TT,CT}) where {T,TT,CT}
    print(io, "PatchworkMajoranaSum(", msum.nsites, msum.spinful ? " spinful sites, " : " sites, ",
        length(msum.cover.patches), " patches, ", length(msum), " Majorana strings, ", CT, ")")
end

# the coefficients by `MajoranaString`, as by integer
getcoeff(msum::PatchworkMajoranaSum, term::MajoranaString) = getcoeff(msum, term.gammas)
set!(msum::PatchworkMajoranaSum, term::MajoranaString, coeff) = set!(msum, term.gammas, coeff)
add!(msum::PatchworkMajoranaSum, term::MajoranaString, coeff) = add!(msum, term.gammas, coeff)

# the error of a string outside the patches
outsidemessage(::PatchworkMajoranaSum, term) = "the sum does not hold the string $(bitstring(term))"


## States and overlaps

# The expectation of the string of γγ' alone on the fermions of `patch` in a Fock state, the product of their parities
# 2n_f - 1; every other string of a Fock state has expectation zero.
function fockvalue(patch::Unsigned, fock::FockState)
    value = 1
    for bit in eachbit(patch)
        if !MajoranaPropagation._fock_has_fermion(fock.occupied_sites, qubitof(bit))
            value = -value
        end
    end
    return value
end

"""
    fockstate!(msum::PatchworkMajoranaSum, fock::FockState)

Sets a sum in the Majorana basis to a Fock state of MajoranaPropagation: the expectation of every string of the
occupation parities iγγ' = 2n - 1 alone, ±1, and 0 for every other string.
"""
function fockstate!(msum::PatchworkMajoranaSum, fock::FockState)
    for (patch, block) in zip(msum.cover.patches, msum.blocks)
        # the string with γγ' on every fermion of the patch is the first of its patch vector
        fill!(block, 0)
        block[1] = fockvalue(patch, fock)
    end
    return msum
end

"""
    overlapwithfock(msum::PatchworkMajoranaSum, fock::FockState)

The expectation ⟨F|O|F⟩ of the operator a sum in the Majorana basis holds in a Fock state of MajoranaPropagation.
"""
function overlapwithfock(msum::PatchworkMajoranaSum, fock::FockState)
    overlap = 0.0
    for (patch, block) in zip(msum.cover.patches, msum.blocks)
        overlap += block[1] * fockvalue(patch, fock)
    end
    return overlap
end

# Two sums with the same patches multiply their patch vectors, and any other two, a `MajoranaSum` among them, are
# taken by MajoranaPropagation string by string.
function MajoranaPropagation.scalarproduct(msum::PatchworkMajoranaSum, other::PatchworkMajoranaSum)
    if !samelayout(msum, other)
        return invoke(MajoranaPropagation.scalarproduct, Tuple{AbstractMajoranaSum,AbstractMajoranaSum}, msum, other)
    end
    return blockproduct(msum, other)
end


## Product states in the Majorana basis

# The expectations ⟨M(V)⟩ of the even strings V on the fermions of a block in its state, in the phase of the sum, as a
# dictionary over the strings (integers of type TT) whose expectation is not zero: the modes as matrices on the
# occupations of the block's fermions, γ_f = c_f + c_f† and γ'_f = i (c_f† - c_f) in the Jordan–Wigner order of the
# fermions, so that iγ_f γ'_f = 2n_f - 1, multiplied in increasing order.
function blocktable(::Type{TT}, block) where {TT}
    nfermions = length(block.fermions)
    state = blockstate(block)
    modes = [mode for operator in fermionoperators(nfermions)
             for mode in (operator + operator', im * (operator' - operator))]
    table = Dict{TT,Float64}()
    for letters in 0:4^nfermions-1
        if isodd(count_ones(letters))
            continue
        end
        term = zero(TT)
        for (j, fermion) in enumerate(block.fermions)
            term = setpauli(term, (letters >> (2j - 2)) & 3, fermion)
        end
        matrix = Matrix{ComplexF64}(I, 2^nfermions, 2^nfermions)
        for (k, mode) in enumerate(modes)
            if (letters >> (k - 1)) & 1 == 1
                matrix = matrix * mode
            end
        end
        value = real(im^hermitianexponent(count_ones(letters)) * dot(state, matrix * state))
        if abs(value) > 1e-14
            table[term] = value
        end
    end
    return table
end

# The blocks with the masks of their modes and the tables of their strings, for `productvalue`.
blocktables(::Type{TT}, blocks) where {TT} =
    [(reduce(|, (setpauli(zero(TT), 3, fermion) for fermion in block.fermions)), blocktable(TT, block))
     for block in blocks]

# The expectation ⟨M(V)⟩ of the string `term` in the product of the blocks, in the phase of the sum: the expectations
# of its parts on the blocks, all even since every block has even parity, times the sign that orders them,
# M(V_1) ⋯ M(V_m) = i^K M(V).
function productvalue(term::TT, tables) where {TT}
    value = 1.0
    product = zero(TT)
    exponent = 0
    for (mask, table) in tables
        part = term & mask
        if part == 0
            continue
        end
        if isodd(count_ones(part))
            return 0.0
        end
        block_value = get(table, part, 0.0)
        if block_value == 0
            return 0.0
        end
        exponent += productexponent(product, part)
        product ⊻= part
        value *= block_value
    end
    if isodd(exponent)
        throw(ErrorException("the product of even strings has an odd phase"))
    end
    return mod(exponent, 4) == 2 ? -value : value
end

"""
    productstate!(msum::PatchworkMajoranaSum, blocks)
    productstate!(dsum::PatchworkDiracSum, blocks)

Sets the sum to the product state of `blocks`, which hold all its fermions, each an object with a field `fermions`,
the fermions it holds in increasing order and numbered as in MajoranaPropagation, and a field `terms`, its state as
pairs of an occupation, bit f - 1 for fermion f, and its amplitude, made from the vacuum by the creation operators of
the occupied fermions in increasing order. Every block has to have even parity, and for a `PatchworkDiracSum` to
conserve the number of particles of either spin.
"""
function productstate!(msum::PatchworkMajoranaSum{T,TT}, blocks) where {T,TT}
    blockindices(nfermions(msum), blocks)
    tables = blocktables(TT, blocks)
    Threads.@threads for patch_index in eachindex(msum.cover.patches)
        patch = msum.cover.patches[patch_index]
        block = msum.blocks[patch_index]
        for (index, term) in enumerate(patchstrings(TT, patch))
            block[index] = productvalue(term, tables)
        end
    end
    return msum
end
