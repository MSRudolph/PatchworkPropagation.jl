### dirac.jl
##
# The gates of the Dirac basis: the hops and density gates of MajoranaPropagation that conserve the number of
# particles of either spin. A gate acts on two fermions, the two of one spin that a hop or a density-density gate joins
# or the up and the down fermion of a site, and its local map gives for every pair of letters on them the pairs of
# letters and the weights of the image of their product. The letters of a word on the other fermions stay: the words of
# a block that carry given letters on the gate's fermions take in, word by word, those of the input block that carry
# the input letters there and the same letters elsewhere, a row table of their pairs of indices. A gate on two sites
# moves a letter past the letters of the sites between them, and a term that changes the parity of the letter on its
# second site takes the sign of the odd letters there. The up and the down word commute, so the interaction, which
# keeps the parity of either letter, takes no sign. A gate of two sites, or of one, changes the letters of its sites
# alone, so the supports that agree away from them, an orbit, take their new expectations from one another
# (`OrbitPlan`).
##
###

## Local maps

# The local map of exp(-iθH) on two fermions, H a matrix on them, the first before the second in the order of the
# words: for every output pair of letters, numbered first + 4 second, the input pairs and the weights of the image
# U†(ℓ1 ℓ2)U = Σ w ℓ1' ℓ2', from the traces of the products of letters, which are orthogonal.
function localmap(hamiltonian::Matrix{ComplexF64}, θ::Real)
    operators = fermionoperators(2)
    unitary = exp(-im * θ * hamiltonian)
    words = [letteroperator(operators, 1, first) * letteroperator(operators, 2, second)
             for second in 0:3 for first in 0:3]
    norms = [real(tr(word' * word)) for word in words]
    map = [Tuple{Int,ComplexF64}[] for _ in 1:16]
    for output in 1:16
        image = unitary' * words[output] * unitary
        for input in 1:16
            weight = tr(words[input]' * image) / norms[input]
            if abs(weight) > 1e-14
                push!(map[output], (input - 1, weight))
            end
        end
    end
    return map
end

# the hop c†_1 c_2 + c†_2 c_1 and the interaction n_1 n_2 of two fermions as matrices
function hopmatrix()
    operators = fermionoperators(2)
    return operators[1]' * operators[2] + operators[2]' * operators[1]
end

function interactionmatrix()
    operators = fermionoperators(2)
    return (operators[1]' * operators[1]) * (operators[2]' * operators[2])
end

# the generator of a hop or a density-density gate on two fermions as a matrix
generatormatrix(kind::Symbol) = kind == :hop ? hopmatrix() : interactionmatrix()

# the letters a fermion can carry in a support, as a range of letters: none if it is not there, z, c† or c if it is
letterrange(present::Bool) = present ? (LETTER_Z:LETTER_ANNIHILATE) : (LETTER_NONE:LETTER_NONE)

# The pattern of two input letters on a gate's two fermions, 1 + p1 + 2 p2 for whether there is a letter on the first
# (p1) and on the second (p2): the inputs of a support with the same pattern lie on the same support. A pass looks the
# supports up once and the inputs by their pattern.
letterpattern(first_letter::Int, second_letter::Int) =
    1 + (first_letter != LETTER_NONE) + 2 * (second_letter != LETTER_NONE)

# Whether the words of a support read inputs of a pattern, the words with letters on the gate's fermions (`present`) or
# those without: the image of the identity on the two fermions is the identity, and the image of a string with a
# letter there has no part of it, so the words with letters read the patterns with letters and the others only theirs.
readspattern(present::Bool, pattern::Int) = present == (pattern > 1)

# the mask of the sites of `rest` with the sites of the letters of a pattern
function patternmask(rest::T, first_bit::T, second_bit::T, pattern::Int) where {T}
    mask = rest
    if (pattern - 1) & 1 != 0
        mask |= first_bit
    end
    if (pattern - 1) & 2 != 0
        mask |= second_bit
    end
    return mask
end


## Row tables

# The pairs of indices of the words of a block with the letters `output` on the gate's fermions and of the words of the
# input block with the letters `input` there, for every word of the other letters, and the signs they take; and the
# same for the canonical output words alone, as rows of the blocks: the input by its row, minus the row of its adjoint
# for the others, with its sign times that of its adjoint.
struct RowTable
    outputs::Vector{Int32}
    inputs::Vector{Int32}
    signs::Vector{Float64}
    output_rows::Vector{Int32}
    input_rows::Vector{Int32}
    row_signs::Vector{Float64}
end

# the largest number of letters a word of a gate's spin has besides the gate's, and the slots of the row tables
const ROW_TABLE_SLOTS = (MAX_WORD_LENGTH + 1)^3 * 256

# The slot of the row table for words with `rest` letters besides the gate's, `below_first` and `below_second` of them
# on sites below the gate's first and second site, the output letters (first, second) and the input letters.
rowtableslot(rest, below_first, below_second, output_first, output_second, input_first, input_second) =
    ((((rest * (MAX_WORD_LENGTH + 1) + below_first) * (MAX_WORD_LENGTH + 1) + below_second) * 4 + output_first) * 4 +
     output_second) * 16 + input_first * 4 + input_second + 1

# the row tables made so far, which the threads share (threads.jl)
const ROW_TABLES = Vector{Union{Nothing,RowTable}}(nothing, ROW_TABLE_SLOTS)

# The row table of a slot, made from the words of `rest` letters with the charge that the output letters leave: the
# gate's letters put in among them, the first after `below_first` of them and the second after `below_second`, and the
# sign of the odd letters between the two where the parity of the second letter changes.
function rowtable(rest, below_first, below_second, output_first, output_second, input_first, input_second)
    slot = rowtableslot(rest, below_first, below_second, output_first, output_second, input_first, input_second)
    table = memoized!(ROW_TABLES, slot) do
        return makerowtable(rest, below_first, below_second, output_first, output_second, input_first, input_second)
    end
    return table::RowTable
end

function makerowtable(rest, below_first, below_second, output_first, output_second, input_first, input_second)
    charge = LETTER_CHARGES[output_first + 1] + LETTER_CHARGES[output_second + 1]
    flips = isodd(LETTER_CHARGES[output_second + 1]) != isodd(LETTER_CHARGES[input_second + 1])
    output_length = rest + count(!=(LETTER_NONE), (output_first, output_second))
    input_length = rest + count(!=(LETTER_NONE), (input_first, input_second))
    table = RowTable(Int32[], Int32[], Float64[], Int32[], Int32[], Float64[])
    for number in 0:POW3[rest + 1]-1
        digits = worddigits(number, rest)
        if sum(digitcharge, digits; init=0) != -charge
            continue
        end
        output_index = wordindex(withgateletters(digits, below_first, below_second, output_first, output_second))
        input_index = wordindex(withgateletters(digits, below_first, below_second, input_first, input_second))
        sign = 1.0
        if flips && isodd(count(digit -> digit != 0, digits[below_first+1:below_second]))
            sign = -1.0
        end
        push!(table.outputs, output_index)
        push!(table.inputs, input_index)
        push!(table.signs, sign)
        output_row = WORDS.row[output_length + 1][output_index]
        if output_row > 0
            input_row = WORDS.row[input_length + 1][input_index]
            push!(table.output_rows, output_row)
            push!(table.input_rows, input_row)
            push!(table.row_signs, input_row > 0 ? sign : sign * WORDS.adjoint_sign[input_length + 1][input_index])
        end
    end
    return table
end

# the letters of a word: the digits of the others with the gate's letters put in, those that are not LETTER_NONE
function withgateletters(digits, below_first, below_second, first, second)
    letters = pauliof.(digits)
    if second != LETTER_NONE
        insert!(letters, below_second + 1, second)
    end
    if first != LETTER_NONE
        insert!(letters, below_first + 1, first)
    end
    return letters
end


## The kinds of gates

# the symbol of the gate of the other spin, nothing for a gate on both spins or on spinless fermions
function partnersymbol(symbol::Symbol)
    if symbol == :hopup
        return :hopdn
    elseif symbol == :hopdn
        return :hopup
    elseif symbol == :nup
        return :ndn
    elseif symbol == :ndn
        return :nup
    end
    return nothing
end

# The kind of a gate of MajoranaPropagation the sum propagates through, a hop `:hop`, a density-density gate `:nn`, an
# on-site interaction `:nupndn` or a density `:n`, and the spin of the fermions it acts on, 0 up and 1 down.
function gatekind(dsum::PatchworkDiracSum, symbol::Symbol)
    if dsum.spinful
        kinds = (hopup=(:hop, 0), hopdn=(:hop, 1), nupndn=(:nupndn, 0), nup=(:n, 0), ndn=(:n, 1))
    else
        kinds = (hop=(:hop, 0), nn=(:nn, 0), n=(:n, 0))
    end
    if !haskey(kinds, symbol)
        throw(ArgumentError("a sum of $(dsum.spinful ? "spinful" : "spinless") fermions in the Dirac basis " *
                            "propagates through $(join(keys(kinds), ", ")), not :$symbol"))
    end
    return kinds[symbol]
end

# The words of one spin of a support with their letters on two sites: the mask of their sites, the number of them
# besides the two, and how many of those lie below each of the two.
function gatesites(mask::T, first_site::Int, second_site::Int) where {T}
    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    rest = mask & ~first_bit & ~second_bit
    return rest, count_ones(rest), count_ones(rest & (first_bit - one(T))), count_ones(rest & (second_bit - one(T)))
end


## The orbits of a gate

# The orbits of the sites of a gate, a pair of sites or a site and zero, that the gate changes: the masks of every
# orbit's root, its supports without the gate's sites, and the indices of its supports by their up pattern p↑ and down
# pattern p↓ (as `letterpattern` numbers them) at p↑ + 4 (p↓ - 1), zero where the sum does not hold them. The orbits
# come from the largest to the smallest.
#
# As the cover is closed under subsets, every orbit with a support on the gate's fermions holds a support with a single
# one of them, at the slot 2, 3, 5 or 9 (the up fermion of the first or the second site, then the down fermions; 2 and 5
# for a site). Its representative is the one at the first of these slots: a support of the lists of the gate's
# fermions finds its orbit's root by itself, and keeps it if it has a single gate fermion and no earlier slot of its
# orbit is held. Cut into chunks of a fixed length, the lists are read by the threads chunk by chunk, twice: once for
# the roots and the number of each size, and once to write them, by size and then in the order of the chunks, with
# their members. The plan does not depend on the number of threads.
struct OrbitPlan{T}
    roots::Vector{Tuple{T,T}}
    members::Vector{NTuple{16,Int32}}
end

# the number of supports of a list of the gate's fermions a chunk reads
const CHUNK_LENGTH = 4096

function OrbitPlan(dsum::PatchworkDiracSum{T}, first_site::Int, second_site::Int, thread::Bool) where {T}
    cover = dsum.cover
    if second_site == 0
        bit = bitof(T, first_site)
        fermions = ((bit, zero(T)), (zero(T), bit))
        candidate_lists = (cover.with_up[first_site], cover.with_down[first_site])
        return OrbitPlan(cover, fermions, candidate_lists, bit, zero(T), 2, thread)
    end

    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    fermions = ((first_bit, zero(T)), (second_bit, zero(T)), (zero(T), first_bit), (zero(T), second_bit))
    candidate_lists = (cover.with_up[first_site], cover.with_up[second_site],
        cover.with_down[first_site], cover.with_down[second_site])
    return OrbitPlan(cover, fermions, candidate_lists, first_bit, second_bit, 4, thread)
end

# The plan from the gate's fermions, each as the masks of a support of it alone in the order of their slots, the lists
# of the supports with each, and the number of patterns of a spin, 2 for a site and 4 for a pair of sites.
function OrbitPlan(cover::DiracSupports{T}, fermions::NTuple{N,Tuple{T,T}}, candidate_lists::NTuple{N,Vector{Int}},
    first_bit::T, second_bit::T, npatterns::Int, thread::Bool) where {T,N}

    gate_bits = first_bit | second_bit
    chunks = Tuple{Int,UnitRange{Int}}[]
    for (list_number, list) in enumerate(candidate_lists)
        for start in 1:CHUNK_LENGTH:length(list)
            push!(chunks, (list_number, start:min(start + CHUNK_LENGTH - 1, length(list))))
        end
    end

    # the roots of the orbits the supports of each chunk represent, and how many of them have each size
    nsizes = 2 * MAX_WORD_LENGTH + 1
    chunk_roots = [Tuple{T,T}[] for _ in chunks]
    size_counts = zeros(Int, nsizes, length(chunks))
    foreachitem(eachindex(chunks), thread) do chunk, _
        list_number, range = chunks[chunk]
        list = candidate_lists[list_number]
        for position in range
            up, down = cover.supports[list[position]]
            if count_ones(up & gate_bits) + count_ones(down & gate_bits) != 1
                continue
            end
            root = (up & ~gate_bits, down & ~gate_bits)
            if representsorbit(cover, root, fermions, list_number)
                push!(chunk_roots[chunk], root)
                size_counts[rootsize(root) + 1, chunk] += 1
            end
        end
    end

    # the place before the roots of each size of each chunk, the sizes from the largest and the chunks in order
    size_offsets = similar(size_counts)
    total = 0
    for size_row in nsizes:-1:1, chunk in eachindex(chunks)
        size_offsets[size_row, chunk] = total
        total += size_counts[size_row, chunk]
    end

    roots = Vector{Tuple{T,T}}(undef, total)
    members = Vector{NTuple{16,Int32}}(undef, total)
    foreachitem(eachindex(chunks), thread) do chunk, _
        for root in chunk_roots[chunk]
            size_row = rootsize(root) + 1
            size_offsets[size_row, chunk] += 1
            orbit = size_offsets[size_row, chunk]
            roots[orbit] = root
            members[orbit] = orbitmembers(cover, root, first_bit, second_bit, npatterns)
        end
    end
    return OrbitPlan{T}(roots, members)
end

# the number of fermions of a root
rootsize(root) = count_ones(root[1]) + count_ones(root[2])

# whether the sum holds none of the supports of the root with a single gate fermion at a slot before that of the list
function representsorbit(cover::DiracSupports{T}, root::Tuple{T,T}, fermions, list_number::Int) where {T}
    up_root, down_root = root
    for earlier in 1:list_number-1
        up_fermion, down_fermion = fermions[earlier]
        if haskey(cover.index_of, (up_root | up_fermion, down_root | down_fermion))
            return false
        end
    end
    return true
end

# the indices of the supports of an orbit by their up and down patterns, zero where the sum does not hold them
function orbitmembers(cover::DiracSupports{T}, root::Tuple{T,T}, first_bit::T, second_bit::T,
    npatterns::Int) where {T}

    up_root, down_root = root
    return ntuple(16) do slot
        up_pattern, down_pattern = (slot - 1) % 4 + 1, (slot - 1) ÷ 4 + 1
        if up_pattern > npatterns || down_pattern > npatterns
            return Int32(0)
        end
        support = (patternmask(up_root, first_bit, second_bit, up_pattern),
            patternmask(down_root, first_bit, second_bit, down_pattern))
        return Int32(get(cover.index_of, support, 0))
    end
end

# whether the bit `pattern` - 1 of a set of patterns is set
hasbit(patterns::Int, pattern::Int) = (patterns >> (pattern - 1)) & 1 == 1

# the number of the gate's sites a pattern holds
patternletters(pattern::Int) = ((pattern - 1) & 1) + ((pattern - 1) >> 1)
