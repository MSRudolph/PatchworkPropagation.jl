### dirac.jl
##
# The Dirac basis, for states of fermions that conserve the number of particles, of either spin for spinful fermions.
# On each fermion an operator is a letter: none, z = 1 - 2n, c† or c. The expectation of a product of letters in such a
# state vanishes unless it has as many c† as c of either spin, so the sum holds only the Dirac strings w↑ w↓, products
# of a word w↑ of the up fermions and a word w↓ of the down fermions that each do; spinless fermions are all of the up
# spin and the down word is empty. A word is the product of its letters in increasing order of their sites; words of
# either spin are even and commute.
#
# A word of w fermions with a letter on each is numbered by the base-3 digits of its letters, 0 for z, 1 for c† and 2
# for c, the first digit on the lowest site, and indexed among the words of its length with as many c† as c in
# increasing order of that number (`WORDS`). The support of a product w↑ w↓ is the pair of site masks of its up and of
# its down fermions, and the sum keeps the expectations of the products on a support in a block, a matrix with a row
# per up word and a column per down word, stored by columns.
#
# The adjoint of a word is the word with c† and c exchanged, times the sign (-1)^(k/2) of reversing its k odd letters,
# so that ⟨w↑' w↓'⟩ = s↑ s↓ conj⟨w↑ w↓⟩ for the adjoints w' = s w† of the two words. A block keeps the rows of the
# canonical up words alone, the first of every pair of adjoints and the word of z alone, which is its own adjoint; the
# other rows are read from their adjoints. The sum of the Dirac basis is in sums/dirac.jl.
##
###

# letters of a fermion, as in the local maps of the gates: none, z, c† and c, and their charges
const LETTER_NONE, LETTER_Z, LETTER_CREATE, LETTER_ANNIHILATE = 0, 1, 2, 3
const LETTER_CHARGES = (0, 0, 1, -1)

# the digit of a letter in the number of a word is `digitof` of basis/paulis.jl and the letter of a digit `pauliof`
digitcharge(digit::Integer) = LETTER_CHARGES[digit + 2]

# the longest words the tables number: twelve sites of one spin in a support
const MAX_WORD_LENGTH = 12

# The words of each length with as many c† as c: their numbers in increasing order, and for every number its index
# among them, zero for the others; for every word the index of its adjoint and the sign s of w' = s w†, and its row in a
# block, the row of a canonical word and minus the row of the adjoint of the others; and the canonical words in the
# order of their rows.
struct WordTable
    numbers::Vector{Vector{Int}}
    index::Vector{Vector{Int32}}
    adjoint::Vector{Vector{Int32}}
    adjoint_sign::Vector{Vector{Float64}}
    row::Vector{Vector{Int32}}
    canonical::Vector{Vector{Int32}}
end

# the digits of a word number of `length` letters, the first on the lowest site
worddigits(number::Int, length::Int) = [(number ÷ POW3[k]) % 3 for k in 1:length]

# the number of a word from its digits
wordnumber(digits) = sum(digit * POW3[k] for (k, digit) in enumerate(digits); init=0)

wordcharge(number::Int, length::Int) = sum(digitcharge((number ÷ POW3[k]) % 3) for k in 1:length; init=0)

function WordTable(maxlength::Int)
    table = WordTable(Vector{Int}[], Vector{Int32}[], Vector{Int32}[], Vector{Float64}[], Vector{Int32}[],
        Vector{Int32}[])
    for length in 0:maxlength
        neutral = [number for number in 0:POW3[length + 1]-1 if wordcharge(number, length) == 0]
        positions = zeros(Int32, POW3[length + 1])
        for (k, number) in enumerate(neutral)
            positions[number + 1] = k
        end
        adjoint = Int32[]
        adjoint_sign = Float64[]
        for number in neutral
            digits = worddigits(number, length)
            push!(adjoint, positions[wordnumber([digit == 0 ? 0 : 3 - digit for digit in digits]) + 1])
            push!(adjoint_sign, iseven(count(!=(0), digits) ÷ 2) ? 1.0 : -1.0)
        end
        canonical = Int32[k for k in eachindex(neutral) if k <= adjoint[k]]
        row = zeros(Int32, Base.length(neutral))
        for (r, k) in enumerate(canonical)
            row[k] = r
            row[adjoint[k]] = k == adjoint[k] ? r : -r
        end
        push!(table.numbers, neutral)
        push!(table.index, positions)
        push!(table.adjoint, adjoint)
        push!(table.adjoint_sign, adjoint_sign)
        push!(table.row, row)
        push!(table.canonical, canonical)
    end
    return table
end

const WORDS = WordTable(MAX_WORD_LENGTH)

# the number of words of `length` letters with as many c† as c, and of the canonical ones among them
wordcount(length::Integer) = Base.length(WORDS.numbers[length + 1])
canonicalcount(length::Integer) = Base.length(WORDS.canonical[length + 1])

# the letters of the word of index `index` among those of `length` letters
wordletters(index::Integer, length::Integer) = pauliof.(worddigits(WORDS.numbers[length + 1][index], length))

# the index of the word with the letters `letters`, none of them LETTER_NONE, zero if it does not have as many c† as c
wordindex(letters) = Int(WORDS.index[length(letters) + 1][wordnumber(digitof.(letters)) + 1])


## The letters as matrices

# The annihilation operators of `nfermions` fermions in the Jordan–Wigner order of their numbers, as matrices on the
# occupations with fermion j at bit j - 1.
function fermionoperators(nfermions::Int)
    dimension = 2^nfermions
    operators = Matrix{ComplexF64}[]
    for j in 1:nfermions
        operator = zeros(ComplexF64, dimension, dimension)
        for occupation in 0:dimension-1
            if (occupation >> (j - 1)) & 1 == 1
                sign = isodd(count_ones(occupation & ((1 << (j - 1)) - 1))) ? -1 : 1
                operator[occupation ⊻ (1 << (j - 1)) + 1, occupation + 1] = sign
            end
        end
        push!(operators, operator)
    end
    return operators
end

# The state of a block of fermions as a vector over the occupations of its fermions, the j-th at bit j - 1, from the
# pairs of an occupation, bit f - 1 for the fermion f, and its amplitude in `block.terms`.
function blockstate(block)
    state = zeros(ComplexF64, 2^length(block.fermions))
    for (occupation, amplitude) in block.terms
        local_occupation = 0
        for (j, fermion) in enumerate(block.fermions)
            if (occupation >> (fermion - 1)) & 1 == 1
                local_occupation |= 1 << (j - 1)
            end
        end
        state[local_occupation + 1] += amplitude
    end
    return state
end

# the index of the block of `blocks` that holds each of the `nfermions` fermions, all of which the blocks have to hold
function blockindices(nfermions::Int, blocks)
    block_of = zeros(Int, nfermions)
    for (k, block) in enumerate(blocks), fermion in block.fermions
        block_of[fermion] = k
    end
    if any(==(0), block_of)
        throw(ArgumentError("the blocks do not hold every fermion of the sum"))
    end
    return block_of
end

# the letter `letter` on the fermion j as a matrix
function letteroperator(operators, j::Int, letter::Int)
    annihilate = operators[j]
    if letter == LETTER_NONE
        return Matrix{ComplexF64}(I, size(annihilate)...)
    elseif letter == LETTER_Z
        return I - 2 * annihilate' * annihilate
    elseif letter == LETTER_CREATE
        return Matrix(annihilate')
    else
        return annihilate
    end
end
