### dirac.jl
##
# The sum in the Dirac basis (basis/dirac.jl): its supports, the expectations it holds of Dirac strings and of
# Majorana strings, and its product states. It is a term sum of PauliPropagation (sums/storage.jl) whose terms are
# the Dirac strings w↑ w↓ it holds, as integers with the letter of fermion f in bits 2f - 2 and 2f - 1, none, z, c†
# and c as 0, 1, 2 and 3: the canonical up words with every down word on every support.
##
###

## The sum and its supports

# The supports of the Dirac basis: pairs of masks of the sites of their up and of their down fermions, closed under
# taking subsets and sorted by the down mask and then the up mask, the empty support first; the index of every
# support; and the supports holding the up fermion, and those holding the down fermion, of every site, in increasing
# order.
struct DiracSupports{T<:Unsigned}
    supports::Vector{Tuple{T,T}}
    index_of::Dict{Tuple{T,T},Int}
    with_up::Vector{Vector{Int}}
    with_down::Vector{Vector{Int}}
end

"""
    PatchworkDiracSum([F,] nsites, bonds, ℓ; spinful=false)
    PatchworkDiracSum([F,] nsites, clusters; spinful=false)

A sum on `nsites` sites of fermions, numbered from 1 as in MajoranaPropagation, holding a state that conserves the
number of particles of either spin by the expectation values of its Dirac strings, the products of the letters
z = 1 - 2n, c† and c with as many c† as c of either spin, on every set of fermions of its clusters of sites, all zero.
Given `bonds`, pairs of sites, and the expansion order ℓ, the clusters are the connected sets of at most ℓ sites of
their graph; given `clusters`, collections of sites, they are those. With `spinful`, every site carries an up and a
down fermion, 2i - 1 and 2i for site i as in MajoranaPropagation; otherwise a site is one fermion. The expectations
are complex, of the type `Complex{F}`, `F` Float64 by default. The sum propagates in the Schrödinger picture through
the hops and density gates of MajoranaPropagation, truncating the strings that leave its clusters or closing them
with a closure of one's own.

The sum is a term sum of PauliPropagation whose terms are its Dirac strings, the letters none, z, c† and c of a fermion
as 0 to 3 in its two bits: `getcoeff` reads any Dirac string with as many c† as c of either spin on its supports, also
from the adjoint of a string it keeps, and `set!` and `add!` write the strings it keeps. The expectation of a Majorana
string of MajoranaPropagation is `getcoeff(dsum, ::MajoranaString)`, and ⟨O⟩ for a `MajoranaSum` O is
`scalarproduct(dsum, O)`; `zexpectation` reads the strings of z alone. `productstate!` sets the sum to a product state
of blocks of fermions.
"""
struct PatchworkDiracSum{T<:Unsigned,CT<:Complex} <: PropagationBase.AbstractTermSum
    nsites::Int
    spinful::Bool
    cover::DiracSupports{T}
    blocks::Vector{Vector{CT}}
end

PatchworkDiracSum(nsites::Integer, args...; kwargs...) = PatchworkDiracSum(Float64, nsites, args...; kwargs...)

PatchworkDiracSum(::Type{F}, nsites::Integer, bonds, ℓ::Integer; kwargs...) where {F<:AbstractFloat} =
    PatchworkDiracSum(F, nsites, connectedpatches(bonds, ℓ; nqubits=nsites); kwargs...)

function PatchworkDiracSum(::Type{F}, nsites::Integer, clusters; spinful::Bool=false) where {F<:AbstractFloat}
    checkelements(nsites, clusters, "sites")
    cover = DiracSupports(nsites, spinful, clusters)
    blocks = [zeros(Complex{F}, blocklength(support)) for support in cover.supports]
    return PatchworkDiracSum(Int(nsites), spinful, cover, blocks)
end

function DiracSupports(nsites::Integer, spinful::Bool, clusters)
    T = masktype(nsites)
    found = Set{Tuple{T,T}}()
    for cluster in clusters
        if length(cluster) > MAX_WORD_LENGTH
            throw(ArgumentError("a cluster of more than $MAX_WORD_LENGTH sites is too large"))
        end
        mask = maskof(T, cluster)
        for up in eachsubset(mask), down in (spinful ? eachsubset(mask) : (zero(T),))
            push!(found, (up, down))
        end
    end

    supports = sort!(collect(found); by=support -> (support[2], support[1]))
    index_of = Dict(support => k for (k, support) in enumerate(supports))
    with_up = [Int[] for _ in 1:nsites]
    with_down = [Int[] for _ in 1:nsites]
    for (k, (up, down)) in enumerate(supports)
        for bit in eachbit(up)
            push!(with_up[qubitof(bit)], k)
        end
        for bit in eachbit(down)
            push!(with_down[qubitof(bit)], k)
        end
    end
    return DiracSupports{T}(supports, index_of, with_up, with_down)
end

PropagationBase.nsites(dsum::PatchworkDiracSum) = dsum.nsites
nfermions(dsum::PatchworkDiracSum) = dsum.spinful ? 2 * dsum.nsites : dsum.nsites
coefftype(::PatchworkDiracSum{T,CT}) where {T,CT} = CT

# the numbers of rows (canonical up words), columns (down words) and entries of the block of a support
blockrows(support) = canonicalcount(count_ones(support[1]))
blockcolumns(support) = wordcount(count_ones(support[2]))
blocklength(support) = blockrows(support) * blockcolumns(support)

# the fermion of MajoranaPropagation of a site and a spin, 0 up and 1 down, and the site and spin of a fermion
fermionof(dsum::PatchworkDiracSum, site::Integer, spin::Integer) = dsum.spinful ? 2 * site - 1 + spin : Int(site)
siteof(dsum::PatchworkDiracSum, fermion::Integer) = dsum.spinful ? (fermion + 1) ÷ 2 : Int(fermion)
spinof(dsum::PatchworkDiracSum, fermion::Integer) = dsum.spinful ? (fermion + 1) % 2 : 0

function Base.show(io::IO, dsum::PatchworkDiracSum{T,CT}) where {T,CT}
    print(io, "PatchworkDiracSum(", dsum.nsites, dsum.spinful ? " spinful sites, " : " sites, ",
        length(dsum.cover.supports), " supports, ", length(dsum), " Dirac strings, ", CT, ")")
end


## The Dirac strings as terms

# the strings as the storage reads them (sums/storage.jl): their integer type, those of a block in order, the
# places of all of them, and a sum with other blocks
stringtype(dsum::PatchworkDiracSum) = getinttype(nfermions(dsum))
layoutof(dsum::PatchworkDiracSum) = (PatchworkDiracSum, dsum.nsites, dsum.spinful, dsum.cover.supports)
withblocks(dsum::PatchworkDiracSum, blocks) = PatchworkDiracSum(dsum.nsites, dsum.spinful, dsum.cover, blocks)

# The strings of the block of the support `support_index` in its order, by columns: every canonical up word with
# every down word.
function patchterms(dsum::PatchworkDiracSum, support_index::Int)
    TT = stringtype(dsum)
    up, down = dsum.cover.supports[support_index]
    up_fermions = [fermionof(dsum, site, 0) for site in qubitsof(up)]
    down_fermions = [fermionof(dsum, site, 1) for site in qubitsof(down)]
    up_length, down_length = length(up_fermions), length(down_fermions)
    return (stringat(TT, up_fermions, WORDS.numbers[up_length + 1][WORDS.canonical[up_length + 1][row]]) |
            stringat(TT, down_fermions, WORDS.numbers[down_length + 1][column])
            for column in 1:wordcount(down_length) for row in 1:canonicalcount(up_length))
end

# the up and the down sites of the string `term` and the letters of its up and its down word on them, in increasing
# order of the sites
function termwords(dsum::PatchworkDiracSum, term::Integer)
    up_sites, up_letters, down_sites, down_letters = Int[], Int[], Int[], Int[]
    for fermion in 1:nfermions(dsum)
        letter = Int(getpauli(term, fermion))
        if letter == LETTER_NONE
            continue
        end
        if spinof(dsum, fermion) == 0
            push!(up_sites, siteof(dsum, fermion))
            push!(up_letters, letter)
        else
            push!(down_sites, siteof(dsum, fermion))
            push!(down_letters, letter)
        end
    end
    return up_sites, up_letters, down_sites, down_letters
end

# The index of the block that keeps the string `term` and its index in the block, (0, 0) for a string the sum does
# not keep: one off its supports, or with a word that has not as many c† as c, or with an up word that is not
# canonical, which the sum reads from its adjoint.
function locate(dsum::PatchworkDiracSum{T}, term::Integer) where {T}
    up_sites, up_letters, down_sites, down_letters = termwords(dsum, term)
    support_index = get(dsum.cover.index_of, (maskof(T, up_sites), maskof(T, down_sites)), 0)
    up_word, down_word = wordindex(up_letters), wordindex(down_letters)
    if support_index == 0 || up_word == 0 || down_word == 0
        return 0, 0
    end
    row = WORDS.row[length(up_letters) + 1][up_word]
    if row < 0
        return 0, 0
    end
    return support_index, row + canonicalcount(length(up_letters)) * (down_word - 1)
end

"""
    getcoeff(dsum::PatchworkDiracSum, term::Integer)
    getcoeff(dsum::PatchworkDiracSum, term::MajoranaString)

The expectation of the Dirac string `term`, as the sum keeps it or reads it from its adjoint; zero if the sum does
not hold it. Of a `MajoranaString`, the expectation of the Majorana string of MajoranaPropagation.
"""
getcoeff(dsum::PatchworkDiracSum, term::Integer) =
    coefftype(dsum)(wordexpectation(dsum, termwords(dsum, term)...))

getcoeff(dsum::PatchworkDiracSum, term::MajoranaString) = majoranavalue(dsum, convert(stringtype(dsum), term.gammas))

# the error of a string the sum does not keep
outsidemessage(::PatchworkDiracSum, term) = "the sum does not keep the Dirac string $(bitstring(term))"

# ⟨O⟩ for a `MajoranaSum` O from the expectations of its Majorana strings.
function MajoranaPropagation.scalarproduct(dsum::PatchworkDiracSum, operator::MajoranaSum)
    product = 0.0
    for (term, coeff) in operator
        product += coeff * majoranavalue(dsum, convert(stringtype(dsum), term))
    end
    return product
end


# the index of the block that holds the strings on a support, zero if the sum does not hold them
locatesupport(dsum::PatchworkDiracSum{T}, support::Tuple{T,T}) where {T} = get(dsum.cover.index_of, support, 0)


## Expectations

# The expectation of the product of the word with the letters `up_letters` on the up fermions of `up_sites` and the
# word with `down_letters` on the down fermions of `down_sites`, both in increasing order of the sites, read as the
# sum keeps it; zero if the words do not have as many c† as c or the sum does not hold their support.
function wordexpectation(dsum::PatchworkDiracSum{T}, up_sites, up_letters, down_sites, down_letters) where {T}
    support_index = locatesupport(dsum, (maskof(T, up_sites), maskof(T, down_sites)))
    if support_index == 0
        return 0.0im
    end
    up_word, down_word = wordindex(up_letters), wordindex(down_letters)
    up_length, down_length = length(up_letters), length(down_letters)
    if up_word == 0 || down_word == 0
        return 0.0im
    end

    block = dsum.blocks[support_index]
    rows = canonicalcount(up_length)
    row = WORDS.row[up_length + 1][up_word]
    if row > 0
        return ComplexF64(block[row + rows * (down_word - 1)])
    end
    return WORDS.adjoint_sign[up_length + 1][up_word] * WORDS.adjoint_sign[down_length + 1][down_word] *
           conj(ComplexF64(block[-row + rows * (WORDS.adjoint[down_length + 1][down_word] - 1)]))
end

"""
    zexpectation(dsum::PatchworkDiracSum, up_sites, down_sites=())

The expectation of the product of z = 1 - 2n on the up fermions of `up_sites` and on the down fermions of
`down_sites`, the fermions of `up_sites` for spinless fermions, in a Dirac sum; zero if the sum does
not hold their support.
"""
function zexpectation(dsum::PatchworkDiracSum{T}, up_sites, down_sites=()) where {T}
    support_index = locatesupport(dsum, (maskof(T, up_sites), maskof(T, down_sites)))
    if support_index == 0
        return 0.0
    end
    # the word with z on every fermion is the word of number zero, the first of its length
    return Float64(real(dsum.blocks[support_index][1]))
end

# The expectation ⟨M_MP(V)⟩ of a Majorana string in the state a Dirac sum holds: the string written
# as a sum of products of letters. The modes of a fermion are γ_f = c_f + c†_f and γ'_f = i (c†_f - c_f) in terms of
# its fermionic operators, which carry the Jordan–Wigner strings themselves, and γ_f γ'_f = i z_f; the string
# i^(⌊w/2⌋ mod 2) γ_v1 ⋯ γ_vw is the phase times the product of the local parts of its fermions in increasing order,
# each a sum of letters, and a product of letters in the order of the fermions is the Dirac string w↑ w↓ of its up word
# and its down word with the sign of the odd down letters that pass the odd up letters of higher sites.
function majoranavalue(dsum::PatchworkDiracSum, term::Integer)
    weight = count_ones(term)
    if isodd(weight)
        return 0.0
    end

    # the letters and coefficients of the local part of every fermion with a mode, with the fermion
    locals = Vector{Tuple{Int,Vector{Tuple{Int,ComplexF64}}}}()
    for fermion in 1:nfermions(dsum)
        modes = Int(getpauli(term, fermion))
        if modes == 1
            push!(locals, (fermion, [(LETTER_ANNIHILATE, 1.0 + 0im), (LETTER_CREATE, 1.0 + 0im)]))
        elseif modes == 2
            push!(locals, (fermion, [(LETTER_CREATE, 1.0im), (LETTER_ANNIHILATE, -1.0im)]))
        elseif modes == 3
            push!(locals, (fermion, [(LETTER_Z, 1.0im)]))
        end
    end
    phase = im^((weight >> 1) & 1)

    total = 0.0im
    fermions = [fermion for (fermion, _) in locals]
    letters = zeros(Int, length(locals))
    choices = ones(Int, length(locals))
    while true
        coefficient = phase
        for (k, (_, options)) in enumerate(locals)
            letters[k] = options[choices[k]][1]
            coefficient *= options[choices[k]][2]
        end
        total += coefficient * productexpectation(dsum, fermions, letters)

        # the next choice of letters, one option further like a counter
        k = 1
        while k <= length(locals) && choices[k] == length(locals[k][2])
            choices[k] = 1
            k += 1
        end
        if k > length(locals)
            break
        end
        choices[k] += 1
    end
    return real(total)
end

# The expectation of the product of the letters `letters` on the fermions `fermions`, in increasing order, a letter
# none leaving its fermion out: the Dirac string w↑ w↓ with the sign of reordering the odd letters.
function productexpectation(dsum::PatchworkDiracSum, fermions, letters)
    up_sites, up_letters, down_sites, down_letters = Int[], Int[], Int[], Int[]
    sign = 1.0
    for (fermion, letter) in zip(fermions, letters)
        if letter == LETTER_NONE
            continue
        end
        if spinof(dsum, fermion) == 0
            push!(up_sites, siteof(dsum, fermion))
            push!(up_letters, letter)
        else
            # an odd down letter passes the odd up letters of the higher sites, which come later in fermion order
            if letter != LETTER_Z
                site = siteof(dsum, fermion)
                passed = count(k -> up_sites[k] > site && up_letters[k] != LETTER_Z, eachindex(up_sites))
                for (other_fermion, other_letter) in zip(fermions, letters)
                    if spinof(dsum, other_fermion) == 0 && siteof(dsum, other_fermion) > site &&
                       other_letter != LETTER_NONE && other_letter != LETTER_Z &&
                       !(siteof(dsum, other_fermion) in up_sites)
                        passed += 1
                    end
                end
                if isodd(passed)
                    sign = -sign
                end
            end
            push!(down_sites, siteof(dsum, fermion))
            push!(down_letters, letter)
        end
    end
    return sign * wordexpectation(dsum, up_sites, up_letters, down_sites, down_letters)
end


## States

function productstate!(dsum::PatchworkDiracSum, blocks)
    block_of = blockindices(nfermions(dsum), blocks)
    place_of = zeros(Int, nfermions(dsum))
    for block in blocks, (slot, fermion) in enumerate(block.fermions)
        place_of[fermion] = 4^(slot - 1)
    end
    tables = [blocktable(dsum, block) for block in blocks]

    Threads.@threads for support_index in eachindex(dsum.cover.supports)
        fillproducts!(dsum, support_index, block_of, place_of, tables)
    end
    return dsum
end

# The expectations of the strings on a support in the product of the blocks: the letters reordered block by block,
# with the sign of the odd ones passing each other, times the expectations of their parts in their blocks, each part
# its up letters before its down letters, read from the tables of the blocks by the place values of their fermions.
function fillproducts!(dsum::PatchworkDiracSum, support_index::Int, block_of, place_of, tables)
    up, down = dsum.cover.supports[support_index]
    block = dsum.blocks[support_index]
    up_sites, down_sites = qubitsof(up), qubitsof(down)
    up_length, down_length = length(up_sites), length(down_sites)
    # every letter of a string in its order, the up letters before the down letters: the block of its fermion, the
    # place value of the fermion in the block's table, and its position in the order block by block
    fermions = [[fermionof(dsum, site, 0) for site in up_sites]; [fermionof(dsum, site, 1) for site in down_sites]]
    letter_blocks = block_of[fermions]
    place_values = place_of[fermions]
    keys = [(block_of[fermion], spinof(dsum, fermion), fermion) for fermion in fermions]
    positions = invperm(sortperm(keys))
    touched = unique(letter_blocks)
    codes = zeros(Int, length(tables))
    digits = zeros(Int, up_length + down_length)

    rows = blockrows((up, down))
    for column in 1:blockcolumns((up, down)), row in 1:rows
        up_number = WORDS.numbers[up_length + 1][WORDS.canonical[up_length + 1][row]]
        down_number = WORDS.numbers[down_length + 1][column]
        for k in 1:up_length
            digits[k] = (up_number ÷ POW3[k]) % 3
        end
        for k in 1:down_length
            digits[up_length + k] = (down_number ÷ POW3[k]) % 3
        end

        for b in touched
            codes[b] = 0
        end
        passes = 0
        for second in eachindex(digits)
            codes[letter_blocks[second]] += pauliof(digits[second]) * place_values[second]
            if digits[second] != 0
                for first in 1:second-1
                    if digits[first] != 0 && positions[first] > positions[second]
                        passes += 1
                    end
                end
            end
        end
        value = isodd(passes) ? -1.0 + 0.0im : 1.0 + 0.0im
        for b in touched
            value *= tables[b][codes[b] + 1]
        end
        block[row + rows * (column - 1)] = value
    end
    return block
end

# The expectations of the products of letters on the fermions of a block in its state, the up letters before the down
# letters in increasing order of their fermions, by the number Σ_j ℓ_j 4^(j - 1) of the letters ℓ_j on its j-th
# fermion, from the state vector of the block in the order of its fermions.
function blocktable(dsum::PatchworkDiracSum, block)
    fermions = block.fermions
    nfermions = length(fermions)
    state = blockstate(block)
    operators = fermionoperators(nfermions)
    order = [[j for j in 1:nfermions if spinof(dsum, fermions[j]) == 0];
             [j for j in 1:nfermions if spinof(dsum, fermions[j]) == 1]]
    table = zeros(ComplexF64, 4^nfermions)
    for number in 0:4^nfermions-1
        operator = Matrix{ComplexF64}(I, 2^nfermions, 2^nfermions)
        for j in order
            operator = operator * letteroperator(operators, j, (number >> (2j - 2)) & 3)
        end
        table[number + 1] = dot(state, operator * state)
    end
    return table
end
