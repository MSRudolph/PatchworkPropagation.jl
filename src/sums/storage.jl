### storage.jl
##
# The sums as term sums of PauliPropagation: a `PatchworkPauliSum` is a Pauli sum, a `PatchworkMajoranaSum` a Majorana
# sum of MajoranaPropagation and a `PatchworkDiracSum` a sum of Dirac strings, and all three keep their
# coefficients in the same storage, the blocks of their patches or supports. The terms are not stored but follow from
# their places in the blocks, and are produced in that order, as integers, wherever they are asked for: by `terms` and
# by iterating over the sum, which gives the pairs (term, coefficient) of every term with a place, its coefficient zero
# or not. A term outside the patches has coefficient zero and cannot be given another. Functions that remove terms from
# other term sums, `filter!`, `truncate!`, `delete!` and `empty!`, set their coefficients to zero. The functions of
# PauliPropagation on term sums that this storage does not define, from `norm` and `mult!` to `+`, take the terms and
# coefficients from it.
#
# What the storage needs from a sum: its blocks in the field `blocks`, the terms of every block in the order of its
# coefficients (`patchterms`), their integer type (`stringtype`), what fixes the places of the terms (`layoutof`), a sum
# with other blocks (`withblocks`), the place of a term (`locate`, from `placeof` for a sum of patches), and the
# coefficient a term has to the outside, which for a Majorana string differs from the one stored by the sign of the
# phase of MajoranaPropagation (`interfacecoeff`), with the term at a place (`termat`).
##
###

# The storage of the sums, for the functions of PauliPropagation that dispatch on the storage of a term sum.
struct PatchworkStorage <: PropagationBase.StorageType end

const PatchworkSum = Union{PatchworkPauliSum,PatchworkMajoranaSum,PatchworkDiracSum}

# the sums whose patches hold strings, Pauli or Majorana, which share their cover, their places and their propagation
const PatchSum = Union{PatchworkPauliSum,PatchworkMajoranaSum}

PropagationBase.StorageType(::PatchworkSum) = PatchworkStorage()
PropagationBase.storage(patchwork_sum::PatchworkSum) = patchwork_sum.blocks
PropagationBase._termtype(::PatchworkStorage, patchwork_sum::PatchworkSum) = stringtype(patchwork_sum)
PropagationBase._length(::PatchworkStorage, patchwork_sum::PatchworkSum) = sum(length, patchwork_sum.blocks)

# the coefficient of `term` to the outside from the one stored, and back: the same but for Majorana strings
interfacecoeff(::PatchworkSum, term, coeff) = coeff

# whether every coefficient is the same to the outside as stored, so that functions of the coefficients alone can act
# on the blocks as they are
plaincoefficients(::PatchworkSum) = true

# The terms of the sum in the order of its coefficients, block by block, the empty patch or support first.
PropagationBase._terms(::PatchworkStorage, patchwork_sum::PatchworkSum) =
    Iterators.flatten(patchterms(patchwork_sum, index) for index in eachindex(patchwork_sum.blocks))

"""
    PatchworkCoefficients

The coefficients of a sum in the order of its terms, the blocks of its patches or supports one after the other, each
coefficient as the sum gives it to the outside.
"""
struct PatchworkCoefficients{S}
    patchwork_sum::S
end

PropagationBase._coefficients(::PatchworkStorage, patchwork_sum::PatchworkSum) = PatchworkCoefficients(patchwork_sum)

Base.length(coefficients::PatchworkCoefficients) = length(coefficients.patchwork_sum)
Base.IteratorEltype(::Type{<:PatchworkCoefficients}) = Base.EltypeUnknown()

# the coefficient at `index` in the block `block_index` as the sum gives it to the outside
function interfaceat(patchwork_sum::PatchworkSum, block_index::Int, index::Int)
    value = patchwork_sum.blocks[block_index][index]
    if plaincoefficients(patchwork_sum)
        return value
    end
    return interfacecoeff(patchwork_sum, termat(patchwork_sum, block_index, index), value)
end

# block by block
function Base.iterate(coefficients::PatchworkCoefficients, (block_index, index)=(1, 1))
    blocks = coefficients.patchwork_sum.blocks
    while block_index <= length(blocks) && index > length(blocks[block_index])
        block_index, index = block_index + 1, 1
    end

    if block_index > length(blocks)
        return nothing
    end
    return interfaceat(coefficients.patchwork_sum, block_index, index), (block_index, index + 1)
end

# Calls f(block, index, term) for every term of the sum, block by block.
function foreachstring(f::F, patchwork_sum::PatchworkSum) where {F}
    for (block_index, block) in enumerate(patchwork_sum.blocks)
        for (index, term) in enumerate(patchterms(patchwork_sum, block_index))
            f(block, index, term)
        end
    end
    return patchwork_sum
end

# Two sums with the same layout have their coefficients in the same places.
samelayout(patchwork_sum1::PatchworkSum, patchwork_sum2::PatchworkSum) =
    layoutof(patchwork_sum1) == layoutof(patchwork_sum2)


## Single coefficients

# The index of the block of the string `term` and the index of the string in it, (0, 0) for a string the sum does not
# hold: the patch of the elements the string has a letter on, and the place of its letters in the patch vector in the
# layout of the basis (`placeof`). A Dirac sum locates its strings itself (sums/dirac.jl).
function locate(patchwork_sum::PatchSum, term::Integer)
    T = eltype(patchwork_sum.cover.patches)
    patch = supportmask(T, term, nelements(patchwork_sum))
    patch_index = get(patchwork_sum.cover.index_of, patch, 0)
    if patch_index == 0
        return 0, 0
    end
    index = placeof(patchwork_sum, patch, term)
    if index == 0
        return 0, 0
    end
    return patch_index, index
end

function getcoeff(patchwork_sum::PatchSum, term::Integer)
    block_index, index = locate(patchwork_sum, term)
    if block_index == 0
        return zero(coefftype(patchwork_sum))
    end
    return interfacecoeff(patchwork_sum, term, patchwork_sum.blocks[block_index][index])
end

function set!(patchwork_sum::PatchworkSum, term::Integer, coeff)
    block_index, index = locate(patchwork_sum, term)
    if block_index == 0
        return keepzerooutside(patchwork_sum, term, coeff)
    end
    patchwork_sum.blocks[block_index][index] = interfacecoeff(patchwork_sum, term, coeff)
    return patchwork_sum
end

function add!(patchwork_sum::PatchworkSum, term::Integer, coeff)
    block_index, index = locate(patchwork_sum, term)
    if block_index == 0
        return keepzerooutside(patchwork_sum, term, coeff)
    end
    patchwork_sum.blocks[block_index][index] += interfacecoeff(patchwork_sum, term, coeff)
    return patchwork_sum
end

# A term outside the patches or supports keeps coefficient zero: setting or adding zero leaves the sum as it is,
# anything else is an error.
function keepzerooutside(patchwork_sum::PatchworkSum, term, coeff)
    if !iszero(coeff)
        throw(ArgumentError(outsidemessage(patchwork_sum, term)))
    end
    return patchwork_sum
end

PropagationBase._push!(::PatchworkStorage, patchwork_sum::PatchworkSum, term, coeff) = add!(patchwork_sum, term, coeff)
PropagationBase._sizehint!(::PatchworkStorage, patchwork_sum::PatchworkSum, n) = patchwork_sum


## Whole sums

function PropagationBase._add!(::PatchworkStorage, patchwork_sum::PatchworkSum, other::PatchworkSum)
    if samelayout(patchwork_sum, other)
        for (block, other_block) in zip(patchwork_sum.blocks, other.blocks)
            block .+= other_block
        end
    else
        for (term, coeff) in other
            add!(patchwork_sum, term, coeff)
        end
    end
    return patchwork_sum
end

function PropagationBase._empty!(::PatchworkStorage, patchwork_sum::PatchworkSum)
    foreach(block -> fill!(block, 0), patchwork_sum.blocks)
    return patchwork_sum
end

"""
    maxmixedstate!(patchwork_sum)

Sets the sum to the maximally mixed state: coefficient 1 on the identity, the one term of the empty patch or support,
and 0 on every other term.
"""
function maxmixedstate!(patchwork_sum::PatchworkSum)
    empty!(patchwork_sum)
    patchwork_sum.blocks[1][1] = 1
    return patchwork_sum
end

"""
    similar(patchwork_sum)
    emptylike(patchwork_sum)
    copy(patchwork_sum)

A sum with the patches or supports of `patchwork_sum` and every coefficient zero, or with its coefficients in blocks of
its own; all three share the patches or supports.
"""
PropagationBase._similar(::PatchworkStorage, patchwork_sum::PatchworkSum) = empty!(copy(patchwork_sum))
PropagationBase._emptylike(::PatchworkStorage, patchwork_sum::PatchworkSum) = similar(patchwork_sum)
Base.copy(patchwork_sum::PatchworkSum) = withblocks(patchwork_sum, map(copy, patchwork_sum.blocks))

function Base.copy!(destination::PatchworkSum, source::PatchworkSum)
    if !samelayout(destination, source)
        throw(ArgumentError("copy! needs two sums with the same patches or supports"))
    end
    foreach(copyto!, destination.blocks, source.blocks)
    return destination
end

PauliPropagation.convertcoefftype(::Type{CT}, patchwork_sum::PatchworkSum) where {CT} =
    withblocks(patchwork_sum, [CT.(block) for block in patchwork_sum.blocks])


## Transformations of the coefficients and terms

function PropagationBase._mapcoeffs!(::PatchworkStorage, transform, patchwork_sum::PatchworkSum; thread::Bool=true)
    if plaincoefficients(patchwork_sum)
        foreach(block -> map!(transform, block, block), patchwork_sum.blocks)
        return patchwork_sum
    end
    foreachstring(patchwork_sum) do block, index, term
        block[index] = interfacecoeff(patchwork_sum, term, transform(interfacecoeff(patchwork_sum, term, block[index])))
    end
    return patchwork_sum
end

function PropagationBase._mapcoeffsbypair!(::PatchworkStorage, transform, patchwork_sum::PatchworkSum;
    thread::Bool=true)

    foreachstring(patchwork_sum) do block, index, term
        coeff = transform(term, interfacecoeff(patchwork_sum, term, block[index]))
        block[index] = interfacecoeff(patchwork_sum, term, coeff)
    end
    return patchwork_sum
end

# Every pair (term, coefficient) replaced by the pair `transform` returns for it, which must lie in the patches or
# supports unless its coefficient is zero.
function PropagationBase._map!(::PatchworkStorage, transform, patchwork_sum::PatchworkSum; thread::Bool=true)
    old = copy(patchwork_sum)
    empty!(patchwork_sum)
    for (term, coeff) in old
        add!(patchwork_sum, transform(term, coeff)...)
    end
    return patchwork_sum
end

# The terms for which `keep(term, coefficient)` is false get coefficient zero.
function PropagationBase._filter!(::PatchworkStorage, keep, patchwork_sum::PatchworkSum; thread::Bool=true)
    foreachstring(patchwork_sum) do block, index, term
        if !keep(term, interfacecoeff(patchwork_sum, term, block[index]))
            block[index] = 0
        end
    end
    return patchwork_sum
end

# The terms of a sum have their places, so sorting leaves it as it is, as it leaves a sum held in a dictionary.
PropagationBase._sortterms!(::PatchworkStorage, patchwork_sum::PatchworkSum; kwargs...) = patchwork_sum
PropagationBase._sortcoeffs!(::PatchworkStorage, patchwork_sum::PatchworkSum; kwargs...) = patchwork_sum

# Every term has one place, so there is nothing to merge.
Base.merge!(patchwork_sum::PatchworkSum; thread::Bool=true) = patchwork_sum

"""
    truncate!(patchwork_sum; min_abs_coeff=1e-10, max_weight=Inf, min_rel_coeff=nothing, customtruncfunc=nothing)

The truncations of PauliPropagation, setting coefficients to zero: those below `min_abs_coeff` (or below
`min_rel_coeff` times the largest) in absolute value, those of Pauli strings on more than `max_weight` qubits, and
those for which `customtruncfunc(term, coefficient)` is true.
"""
function PropagationBase.truncate!(patchwork_sum::PatchworkSum; min_abs_coeff::Real=1e-10, max_weight::Real=Inf,
    min_rel_coeff=nothing, customtruncfunc=nothing, thread::Bool=true)

    if !isnothing(min_rel_coeff)
        min_abs_coeff = max(min_abs_coeff, min_rel_coeff * maxabscoeff(patchwork_sum))
    end

    if min_abs_coeff > 0
        for block in patchwork_sum.blocks
            map!(coeff -> abs(coeff) < min_abs_coeff ? zero(coeff) : coeff, block, block)
        end
    end

    if max_weight < Inf
        for (block_index, block) in enumerate(patchwork_sum.blocks)
            if patchweight(patchwork_sum, block_index) > max_weight
                fill!(block, 0)
            end
        end
    end

    if !isnothing(customtruncfunc)
        filter!((term, coeff) -> !customtruncfunc(term, coeff), patchwork_sum)
    end
    return patchwork_sum
end

# the weight of every term of a block, which the sums of Pauli strings have alone
patchweight(::PatchworkSum, block_index::Int) =
    throw(ArgumentError("max_weight truncates the Pauli strings of a PatchworkPauliSum"))


## Reductions

function PropagationBase._mapreduce(::PatchworkStorage, mapper::F, reducer::O, patchwork_sum::PatchworkSum; init,
    neutral, thread::Bool) where {F,O}

    accumulated = init
    for (term, coeff) in patchwork_sum
        accumulated = reducer(accumulated, mapper(term, coeff))
    end
    return accumulated
end

function PropagationBase._mapreducecoeffs(::PatchworkStorage, mapper::F, reducer::O, patchwork_sum::PatchworkSum; init,
    neutral, thread::Bool) where {F,O}

    if plaincoefficients(patchwork_sum)
        return mapreduce(block -> mapreduce(mapper, reducer, block; init), reducer, patchwork_sum.blocks; init)
    end
    return PropagationBase._mapreduce(PatchworkStorage(), (_, coeff) -> mapper(coeff), reducer, patchwork_sum; init,
        neutral, thread)
end

function Base.:(==)(patchwork_sum1::PatchworkSum, patchwork_sum2::PatchworkSum)
    if samelayout(patchwork_sum1, patchwork_sum2)
        return patchwork_sum1.blocks == patchwork_sum2.blocks
    end
    return invoke(==, Tuple{PropagationBase.AbstractTermSum,PropagationBase.AbstractTermSum}, patchwork_sum1,
        patchwork_sum2)
end

# A term is looked up as in a dictionary, so a scalar product loops over the smaller of two sums.
PropagationBase._lookupcost(::PatchworkStorage, patchwork_sum::PatchworkSum) = 1

# The scalar product of two sums with the same layout: the sum of the products of their coefficients in the same
# places, the same for those to the outside, whose signs square to one.
function blockproduct(patchwork_sum1::PatchworkSum, patchwork_sum2::PatchworkSum)
    total = 0.0
    for (block1, block2) in zip(patchwork_sum1.blocks, patchwork_sum2.blocks)
        total += sum(Float64(coeff1) * Float64(coeff2) for (coeff1, coeff2) in zip(block1, block2))
    end
    return total
end
