### dirac.jl
##
# Propagation of a Dirac sum through the hops and density gates of MajoranaPropagation, gate by gate in its
# propagation cache, in the Schrödinger picture: a gate exp(-iθO) takes the expectation of a Dirac string W to that of
# U†WU, which it reads from the strings the image holds by the local map of the gate and its row tables
# (gates/dirac.jl), and truncates those outside the supports or, given a closure of one's own, closes them string by
# string, from the sum as it was before the gate, once the gate's pass is done.
#
# A gate of the down spin acts on the columns of the blocks, a column pass: the output column of a down word takes in
# the columns of the input blocks, over the canonical rows of the up words, which lie one after the other. A gate of
# the up spin acts on the rows, a row pass: the output row takes in the rows of its input blocks, and the rows of the
# words that are not canonical are read from their adjoints. A density scales the rows or the columns in place. A pair
# of an up and a down hop of the same sites, and the interaction, go orbit by orbit (propagation/diracorbits.jl).
##
###

## Preparing the circuit

# The gate `gate` of one spin together with the gate of the other spin of the same sites and angle that follows it.
struct SpinPair <: ParametrizedGate
    gate::FermionicRotation
end

# A Dirac sum holds a state and propagates in the Schrödinger picture; with `pairgates`, the gates of either spin of
# the same sites and angle that follow each other become one `SpinPair`. The conditional closure closes Pauli strings
# alone.
function preparecircuit(cache::DiracCache, circuit, thetas; heisenberg::Bool, closure, pairgates::Bool=false)
    if heisenberg
        throw(ArgumentError("a Dirac sum holds a state and propagates with heisenberg=false"))
    end
    if closure isa ConditionalClosure
        throw(ArgumentError("the conditional closure closes Pauli strings; a Dirac sum takes a closure of one's own"))
    end
    circuit, thetas = PropagationBase._promotecircandparams(circuit, thetas)
    PropagationBase._checknumberofparams(circuit, thetas)
    if !pairgates
        return circuit, thetas
    end

    paired_circuit = ParametrizedGate[]
    paired_thetas = eltype(thetas)[]
    k = 1
    while k <= length(circuit)
        gate, θ = circuit[k], thetas[k]
        partner = partnersymbol(gate.symbol)
        if partner === nothing
            push!(paired_circuit, gate)
            k += 1
        else
            if k == length(circuit) || circuit[k + 1].symbol != partner ||
               sort(circuit[k + 1].sites) != sort(gate.sites) || thetas[k + 1] != θ
                throw(ArgumentError("gate $k is not followed by the gate of the other spin of the same sites " *
                                    "and angle"))
            end
            push!(paired_circuit, SpinPair(gate))
            k += 2
        end
        push!(paired_thetas, θ)
    end
    return paired_circuit, paired_thetas
end


## Applying a gate

# Applies the gates of both spins of a pair at once: the hops of two sites orbit by orbit, or the densities of a site,
# which scale the blocks in place.
function applytoall!(pair::SpinPair, cache::DiracCache, θ; thread::Bool=true, closure=nothing, kwargs...)
    gate = pair.gate
    if gate.symbol in (:hopup, :hopdn)
        dsum = cache.patchwork_sum
        cover = dsum.cover
        first_site, second_site = sort(gate.sites)
        map = localmapof(cache, :hop, θ)
        parts = (sitespart(dsum, first_site, second_site, 0, map), sitespart(dsum, first_site, second_site, 1, map))
        lists = (cover.with_up[first_site], cover.with_up[second_site], cover.with_down[first_site],
            cover.with_down[second_site])
        additions = closureadditions(dsum, parts, lists, closure, thread)
        applypairhop!(cache, (first_site, second_site), θ, thread)
        addestimates!(dsum, additions)
    else
        scalefermions!(cache, only(gate.sites), (0, 1), θ, thread)
    end
    return cache
end

# Applies a gate: a hop or density-density gate of one spin acts on the rows (up) or the columns (down) of the blocks,
# the on-site interaction on both, orbit by orbit, and a density scales the blocks in place.
function applytoall!(gate::FermionicRotation, cache::DiracCache{T}, θ; thread::Bool=true, closure=nothing,
    kwargs...) where {T}

    dsum = cache.patchwork_sum
    cover = dsum.cover
    kind, spin = gatekind(dsum, gate.symbol)
    if kind == :n
        scalefermions!(cache, only(gate.sites), (spin,), θ, thread)
        return cache
    end
    if kind == :nupndn
        site = only(gate.sites)
        part = DiracPart(fermionof(dsum, site, 0), fermionof(dsum, site, 1), localmapof(cache, :nupndn, θ), Int[])
        additions = closureadditions(dsum, (part,), (cover.with_up[site], cover.with_down[site]), closure, thread)
        applyinteraction!(cache, site, θ, thread)
        addestimates!(dsum, additions)
        return cache
    end

    map = localmapof(cache, kind, θ)
    first_site, second_site = sort(gate.sites)
    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    with = spin == 0 ? cover.with_up : cover.with_down
    part = sitespart(dsum, first_site, second_site, spin, map)
    additions = closureadditions(dsum, (part,), (with[first_site], with[second_site]), closure, thread)
    if spin == 0
        lists = (cover.with_up[first_site], cover.with_up[second_site])
        pullchanges!(cache, lists, thread) do output_block, support
            up, down = support
            rest = up & ~first_bit & ~second_bit
            inputs = patterninputs(cover, up != rest) do pattern
                return patternmask(rest, first_bit, second_bit, pattern), down
            end
            sources = ntuple(pattern -> (inputs[pattern], dsum.blocks[max(inputs[pattern], 1)], 0), 4)
            rowpass!(output_block, up, down, first_site, second_site, map, sources)
        end
    else
        lists = (cover.with_down[first_site], cover.with_down[second_site])
        pullchanges!(cache, lists, thread) do output_block, support
            up, down = support
            rest = down & ~first_bit & ~second_bit
            inputs = patterninputs(cover, down != rest) do pattern
                return up, patternmask(rest, first_bit, second_bit, pattern)
            end
            columnpass!(output_block, 0, dsum, up, down, inputs, first_site, second_site, map)
        end
    end
    addestimates!(dsum, additions)
    return cache
end

# the local map of a gate of the kind `kind` by θ, made at the first gate of that kind and angle
localmapof(cache::DiracCache, kind::Symbol, θ) =
    get!(() -> localmap(generatormatrix(kind), θ), cache.workspace.maps, (kind, Float64(θ)))

# The indices of the input supports of the words of a support under a gate on two sites, by the pattern of the input
# letters on the sites (`letterpattern`), `support_of(pattern)` giving the input support: zero where the sum does not
# hold it, or where the words, with letters on the gate's sites or without (`present`), do not read the pattern.
function patterninputs(support_of::F, cover::DiracSupports, present::Bool) where {F}
    return ntuple(pattern -> readspattern(present, pattern) ? get(cover.index_of, support_of(pattern), 0) : 0, 4)
end

# Writes the new expectations of the supports of `lists` into their auxiliary blocks with `pull!(block, support)`, all
# reading the sum as it was before the gate, and puts them in place of the old ones.
function pullchanges!(pull!::F, cache::DiracCache, lists, thread::Bool) where {F}
    dsum = cache.patchwork_sum
    markchanges!(cache, lists)
    foreachitem(eachindex(dsum.cover.supports), thread) do support_index, _
        if cache.changed[support_index]
            pull!(fill!(cache.aux_blocks[support_index], 0), dsum.cover.supports[support_index])
        end
    end
    exchangeblocks!(cache, lists)
    return cache
end


## The column pass

# The strings on the support (up, down) after the gate of the down fermions of two sites, with the local map `map`,
# on the canonical rows of the up words, into `output` from `output_offset`: the column of every down word with the
# letters (first, second) on the two sites takes in the columns of the blocks `inputs` that carry the input letters
# there, by the pattern of those letters, zero where there is none.
function columnpass!(output::Vector{CT}, output_offset::Int, dsum::PatchworkDiracSum{T,CT}, up::T, down::T,
    inputs::NTuple{4,<:Integer}, first_site::Int, second_site::Int, map) where {T,CT}

    rows = canonicalcount(count_ones(up))
    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    _, nrest, below_first, below_second = gatesites(down, first_site, second_site)
    for second in letterrange(down & second_bit != 0), first in letterrange(down & first_bit != 0)
        for (input, weight) in map[first + 4 * second + 1]
            input_first, input_second = input % 4, input ÷ 4
            input_index = inputs[letterpattern(input_first, input_second)]
            if input_index == 0
                continue
            end
            table = rowtable(nrest, below_first, below_second, first, second, input_first, input_second)
            addcolumns!(output, output_offset, rows, dsum.blocks[input_index], table, CT(weight))
        end
    end
    return output
end

# output[r, o] += weight × sign × input[r, i] for every pair (o, i) of the table and every row r of the `rows`
function addcolumns!(output::Vector{CT}, output_offset::Int, rows::Int, input::Vector{CT}, table::RowTable,
    weight::CT) where {CT}

    @inbounds for k in eachindex(table.outputs)
        out_offset = output_offset + rows * (table.outputs[k] - 1)
        in_offset = rows * (table.inputs[k] - 1)
        factor = withsign(weight, table.signs[k])
        @simd for row in 1:rows
            output[out_offset + row] += factor * input[in_offset + row]
        end
    end
    return output
end

# a weight times a sign ±1, in the precision of the weight
withsign(weight, sign::Real) = sign > 0 ? weight : -weight


## The row pass

# The strings on the support (up, down) after the gate of the up fermions of two sites, with the local map `map`,
# into `output`: the row of every canonical up word with the letters (first, second) on the two sites takes in the
# rows of the blocks that carry the input letters there, which `sources` gives by the pattern of those letters as
# (index, block, offset): the block with the canonical rows of the up words of the input mask and the columns of
# `down` from `offset`, or index zero if the sum does not hold it.
function rowpass!(output::Vector{CT}, up::T, down::T, first_site::Int, second_site::Int, map, sources) where {T,CT}
    output_rows = canonicalcount(count_ones(up))
    down_length = count_ones(down)
    columns = wordcount(down_length)
    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    rest, nrest, below_first, below_second = gatesites(up, first_site, second_site)

    for second in letterrange(up & second_bit != 0), first in letterrange(up & first_bit != 0)
        for (input, weight) in map[first + 4 * second + 1]
            input_first, input_second = input % 4, input ÷ 4
            pattern = letterpattern(input_first, input_second)
            input_index, input_block, input_offset = sources[pattern]
            if input_index == 0
                continue
            end

            table = rowtable(nrest, below_first, below_second, first, second, input_first, input_second)
            input_rows = canonicalcount(count_ones(patternmask(rest, first_bit, second_bit, pattern)))
            addrows!(output, output_rows, input_block, input_offset, input_rows, columns, down_length, table,
                CT(weight))
        end
    end
    return output
end

# output[o, c] += weight × sign × input[i, c] for every pair of rows (o, i) of the table and every column c, a row read
# from its adjoint where the table gives minus its row: input[i, c] = s_i s_c conj(input[i', c']) for the adjoints i'
# and c' of the up word i and the down word c, columns of `column_length` down letters.
function addrows!(output::Vector{CT}, output_rows::Int, input::Vector{CT}, input_offset::Int, input_rows::Int,
    columns::Int, column_length::Int, table::RowTable, weight::CT) where {CT}

    adjoint = WORDS.adjoint[column_length + 1]
    adjoint_sign = WORDS.adjoint_sign[column_length + 1]
    @inbounds for column in 1:columns
        out_offset = output_rows * (column - 1)
        in_offset = input_offset + input_rows * (column - 1)
        adjoint_offset = input_offset + input_rows * (adjoint[column] - 1)
        column_sign = adjoint_sign[column]
        for k in eachindex(table.output_rows)
            input_row = table.input_rows[k]
            factor = withsign(weight, table.row_signs[k])
            if input_row > 0
                value = input[in_offset + input_row]
            else
                value = withsign(conj(input[adjoint_offset - input_row]), column_sign)
            end
            output[out_offset + table.output_rows[k]] += factor * value
        end
    end
    return output
end


## The densities

# The density gate exp(-iθn) on the fermions of the spins `spins` of a site takes c† to e^{iθ} c† and c to e^{-iθ} c
# and leaves z: every string with c† or c on such a fermion is scaled in place, the rows of the blocks for the up
# fermion by the letter of their up word on the site and the columns for the down fermion by that of their down word.
function scalefermions!(cache::DiracCache{T,CT}, site::Int, spins, θ, thread::Bool) where {T,CT}
    dsum = cache.patchwork_sum
    cover = dsum.cover
    bit = bitof(T, site)
    phases = (one(CT), CT(cis(θ)), CT(cis(-θ)))
    for spin in spins
        with = spin == 0 ? cover.with_up : cover.with_down
        foreachitem(with[site], thread) do support_index, _
            up, down = cover.supports[support_index]
            block = dsum.blocks[support_index]
            rows = canonicalcount(count_ones(up))
            if spin == 0
                position = count_ones(up & (bit - one(T))) + 1
                for row in 1:rows
                    word = WORDS.numbers[count_ones(up) + 1][WORDS.canonical[count_ones(up) + 1][row]]
                    phase = phases[(word ÷ POW3[position]) % 3 + 1]
                    if phase != 1
                        for column in 0:wordcount(count_ones(down))-1
                            block[row + rows * column] *= phase
                        end
                    end
                end
            else
                position = count_ones(down & (bit - one(T))) + 1
                for column in 1:wordcount(count_ones(down))
                    word = WORDS.numbers[count_ones(down) + 1][column]
                    phase = phases[(word ÷ POW3[position]) % 3 + 1]
                    if phase != 1
                        for row in 1:rows
                            block[row + rows * (column - 1)] *= phase
                        end
                    end
                end
            end
        end
    end
    return cache
end


## Closures string by string

# A local map of a gate on two fermions as it acts on whole Dirac strings: the two fermions, the first before the
# second in the order of the words, the map of their letters, and the fermions between them, whose odd letters sign a
# term that changes the parity of the letter on the second.
struct DiracPart
    first::Int
    second::Int
    map::Vector{Vector{Tuple{Int,ComplexF64}}}
    between::Vector{Int}
end

# the part of a gate on the fermions of the spin `spin` of two sites, in increasing order
sitespart(dsum::PatchworkDiracSum, first_site::Int, second_site::Int, spin::Int, map) =
    DiracPart(fermionof(dsum, first_site, spin), fermionof(dsum, second_site, spin), map,
        [fermionof(dsum, site, spin) for site in first_site+1:second_site-1])

# The inputs of the Dirac string `term` under a gate made of `parts`, with their weights: the strings with other
# letters on the fermions of the parts, by their local maps, each signed by the odd letters between its two fermions
# where it changes the parity of the letter on the second.
function diracinputs(term::TT, parts) where {TT}
    inputs = [(term, one(ComplexF64))]
    for part in parts
        next_inputs = Tuple{TT,ComplexF64}[]
        for (string, weight) in inputs
            first_letter, second_letter = Int(getpauli(string, part.first)), Int(getpauli(string, part.second))
            flipped_by = isodd(count(fermion -> isodd(LETTER_CHARGES[getpauli(string, fermion) + 1]), part.between))
            for (input, map_weight) in part.map[first_letter + 4 * second_letter + 1]
                input_first, input_second = input % 4, input ÷ 4
                input_string = setpauli(setpauli(string, input_first, part.first), input_second, part.second)
                sign = 1
                if flipped_by && isodd(LETTER_CHARGES[second_letter + 1]) != isodd(LETTER_CHARGES[input_second + 1])
                    sign = -1
                end
                push!(next_inputs, (input_string, sign * weight * map_weight))
            end
        end
        inputs = next_inputs
    end
    return inputs
end

# The closure's part of the new expectations under a gate made of `parts`, on the supports of `lists`, from the sum as
# it is before the gate, as (support index, index, value) for every task: a Dirac string the sum keeps takes in the
# weight of each of its inputs outside the supports times the closure's estimate of it. A support that holds the
# gate's fermions together with its own holds all its inputs and is passed over. Nothing without a closure.
function closureadditions(dsum::PatchworkDiracSum{T,CT}, parts, lists, closure, thread::Bool) where {T,CT}
    if closure === nothing
        return nothing
    end

    gate_fermions = [fermion for part in parts for fermion in (part.first, part.second)]
    gate_support = fermionsupport(dsum, gate_fermions)
    additions = [Tuple{Int,Int,CT}[] for _ in 1:Threads.nthreads()]
    foreachitem(unique(vcat(lists...)), thread) do support_index, task
        up, down = dsum.cover.supports[support_index]
        if haskey(dsum.cover.index_of, (up | gate_support[1], down | gate_support[2]))
            return
        end
        outside = [fermion for fermion in gate_fermions if !holdsfermion(dsum, (up, down), fermion)]
        for (index, term) in enumerate(patchterms(dsum, support_index))
            value = zero(CT)
            for (input, weight) in diracinputs(term, parts)
                if !holdsstring(dsum, input)
                    value += weight * closureestimate(closure, input, outside, dsum)
                end
            end
            if value != 0
                push!(additions[task], (support_index, index, value))
            end
        end
    end
    return additions
end

# the sites of the up and of the down fermions of `fermions` as masks
function fermionsupport(dsum::PatchworkDiracSum{T}, fermions) where {T}
    up, down = zero(T), zero(T)
    for fermion in fermions
        if spinof(dsum, fermion) == 0
            up |= bitof(T, siteof(dsum, fermion))
        else
            down |= bitof(T, siteof(dsum, fermion))
        end
    end
    return up, down
end

# whether the support `support` holds the fermion `fermion`
function holdsfermion(dsum::PatchworkDiracSum{T}, support::Tuple{T,T}, fermion::Int) where {T}
    mask = spinof(dsum, fermion) == 0 ? support[1] : support[2]
    return mask & bitof(T, siteof(dsum, fermion)) != 0
end

# the closure's part of the new expectations, added to the blocks after the gate
function addestimates!(dsum::PatchworkDiracSum, additions)
    if additions === nothing
        return dsum
    end
    for task_additions in additions, (support_index, index, value) in task_additions
        dsum.blocks[support_index][index] += value
    end
    return dsum
end

# whether the sum holds the support of the Dirac string `term`
holdsstring(dsum::PatchworkDiracSum, term) = locatesupport(dsum, fermionsupport(dsum, lettered(dsum, term))) != 0

# the fermions on which the string `term` has a letter
lettered(dsum::PatchworkDiracSum, term) = [fermion for fermion in 1:nfermions(dsum) if getpauli(term, fermion) != 0]
