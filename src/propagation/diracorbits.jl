### diracorbits.jl
##
# A pair of hops of two sites and the on-site interaction of a site, orbit by orbit and in place. Such a gate changes
# the letters of its sites alone, so a support (A, B) and the supports that agree with it away from those sites, its
# orbit, the up masks A ∖ g ∪ P↑ and the down masks B ∖ g ∪ P↓ for the subsets P↑ and P↓ of the gate's sites g, take
# their new expectations from one another and from no other support. The orbits of a gate's sites, with the supports
# of each the sum holds, depend on the cover alone; a plan (gates/dirac.jl) keeps them, made at the first gate of
# those sites. A gate reads the blocks of an orbit, computes the new ones in the buffer of its task and writes them
# back in place, the threads taking the orbits one by one.
##
###

# the plan of the orbits of a gate's sites, made at the first gate of them
function orbitplan!(cache::DiracCache, first_site::Int, second_site::Int, thread::Bool)
    key = (first_site, second_site)
    plan = get(cache.workspace.orbit_plans, key, nothing)
    if plan === nothing
        plan = OrbitPlan(cache.patchwork_sum, first_site, second_site, thread)
        cache.workspace.orbit_plans[key] = plan
    end
    return plan
end

# the sums of the sizes before each one
function prefixsums(sizes::NTuple{N,Int}) where {N}
    sums = ntuple(_ -> 0, Val(N))
    total = 0
    for k in 1:N
        sums = Base.setindex(sums, total, k)
        total += sizes[k]
    end
    return sums
end


## A pair of hops

# Applies the up and the down hop of the sites `sites`, both by θ, orbit by orbit.
function applypairhop!(cache::DiracCache, sites, θ, thread::Bool)
    first_site, second_site = sites
    plan = orbitplan!(cache, first_site, second_site, thread)
    map = localmapof(cache, :hop, θ)
    foreachitem(eachindex(plan.roots), thread) do orbit, task
        pairhoporbit!(cache.workspace.temps[task], cache.patchwork_sum, plan.roots[orbit], plan.members[orbit],
            first_site, second_site, map)
    end
    return cache
end

# The new blocks of one orbit under the pair of hops. First the down hop: for every up pattern p↑ and every down
# pattern q↓, the strings after the down hop on the up mask of p↑ and the down mask of q↓, from the blocks of the
# orbit with the up mask of p↑, into `arena`; the down words without letters on the two sites stay, and those blocks
# are copied. Then the up hop: every held support of the orbit but the root takes its block from those of its down
# pattern, written in place, as the arena holds everything the up hop reads.
function pairhoporbit!(arena::Vector{CT}, dsum::PatchworkDiracSum{T,CT}, root::Tuple{T,T}, members::NTuple{16,Int32},
    first_site::Int, second_site::Int, map) where {T,CT}

    up_root, down_root = root
    first_bit, second_bit = bitof(T, first_site), bitof(T, second_site)
    up_length, down_length = count_ones(up_root), count_ones(down_root)

    # the up patterns with an input (bit p↑ - 1) and the down patterns with an output besides the root (bit q↓ - 1)
    input_patterns = 0
    output_patterns = 0
    for slot in 1:16
        if members[slot] != 0
            input_patterns |= 1 << ((slot - 1) % 4)
            if slot != 1
                output_patterns |= 1 << ((slot - 1) ÷ 4)
            end
        end
    end

    # the offsets in the arena of the blocks after the down hop, at the slot p↑ + 4 (q↓ - 1)
    offsets = ntuple(_ -> 0, Val(16))
    total = 0
    for q in 1:4, p in 1:4
        if hasbit(input_patterns, p) && hasbit(output_patterns, q)
            offsets = Base.setindex(offsets, total, p + 4 * (q - 1))
            total += canonicalcount(up_length + patternletters(p)) * wordcount(down_length + patternletters(q))
        end
    end
    if length(arena) < total
        resize!(arena, total)
    end

    # the down hop
    for q in 1:4, p in 1:4
        if !(hasbit(input_patterns, p) && hasbit(output_patterns, q))
            continue
        end
        offset = offsets[p + 4 * (q - 1)]
        block_length = canonicalcount(up_length + patternletters(p)) * wordcount(down_length + patternletters(q))
        if q == 1
            index = members[p]
            if index == 0
                zerorange!(arena, offset, block_length)
            else
                copyto!(arena, offset + 1, dsum.blocks[index], 1, block_length)
            end
        else
            inputs = (members[p], members[p + 4], members[p + 8], members[p + 12])
            zerorange!(arena, offset, block_length)
            columnpass!(arena, offset, dsum, patternmask(up_root, first_bit, second_bit, p),
                patternmask(down_root, first_bit, second_bit, q), inputs, first_site, second_site, map)
        end
    end

    # the up hop, in place
    for q in 1:4, p in 1:4
        index = members[p + 4 * (q - 1)]
        if index == 0 || (p == 1 && q == 1)
            continue
        end
        block = dsum.blocks[index]
        column_offset = 4 * (q - 1)
        if p == 1
            copyto!(block, 1, arena, offsets[1 + column_offset] + 1, length(block))
        else
            source_offsets = (offsets[1 + column_offset], offsets[2 + column_offset], offsets[3 + column_offset],
                offsets[4 + column_offset])
            sources = ((Int(hasbit(input_patterns, 1)), arena, source_offsets[1]),
                (Int(hasbit(input_patterns, 2)), arena, source_offsets[2]),
                (Int(hasbit(input_patterns, 3)), arena, source_offsets[3]),
                (Int(hasbit(input_patterns, 4)), arena, source_offsets[4]))
            rowpass!(fill!(block, 0), patternmask(up_root, first_bit, second_bit, p),
                patternmask(down_root, first_bit, second_bit, q), first_site, second_site, map, sources)
        end
    end
    return
end

# sets `length` entries of `vector` after `offset` to zero
function zerorange!(vector::Vector{CT}, offset::Int, length::Int) where {CT}
    @inbounds @simd for k in offset+1:offset+length
        vector[k] = zero(CT)
    end
    return vector
end

## The interaction

# Applies the on-site interaction of the site `site` by θ, orbit by orbit.
function applyinteraction!(cache::DiracCache, site::Int, θ, thread::Bool)
    plan = orbitplan!(cache, site, 0, thread)
    map = localmapof(cache, :nupndn, θ)
    foreachitem(eachindex(plan.roots), thread) do orbit, task
        interactionorbit!(cache.workspace.temps[task], cache.patchwork_sum, plan.roots[orbit], plan.members[orbit],
            site, map)
    end
    return cache
end

# The new blocks of one orbit under the interaction, its supports with the up, the down or both fermions of the site:
# each from the four blocks of the orbit, as `interactionblock!` makes it, into `arena`, and then written in place.
function interactionorbit!(arena::Vector{CT}, dsum::PatchworkDiracSum{T,CT}, root::Tuple{T,T},
    members::NTuple{16,Int32}, site::Int, map) where {T,CT}

    up_root, down_root = root
    bit = bitof(T, site)
    # the inputs by the pattern of `letterpattern` (up letter first, down letter second) and the outputs among them
    slots = (1, 2, 5, 6)
    inputs = ntuple(pattern -> members[slots[pattern]], 4)
    supports = ((up_root, down_root), (up_root | bit, down_root), (up_root, down_root | bit),
        (up_root | bit, down_root | bit))

    sizes = ntuple(pattern -> pattern > 1 && inputs[pattern] != 0 ? length(dsum.blocks[inputs[pattern]]) : 0, 4)
    offsets = prefixsums(sizes)
    total = offsets[4] + sizes[4]
    if length(arena) < total
        resize!(arena, total)
    end

    for pattern in 2:4
        if inputs[pattern] != 0
            output = view(arena, offsets[pattern]+1:offsets[pattern]+length(dsum.blocks[inputs[pattern]]))
            interactionblock!(fill!(output, 0), dsum, supports[pattern], site, map, inputs, supports)
        end
    end
    for pattern in 2:4
        if inputs[pattern] != 0
            block = dsum.blocks[inputs[pattern]]
            copyto!(block, 1, arena, offsets[pattern] + 1, length(block))
        end
    end
    return
end

# The new expectations of the support `support` under the interaction on the site `site`, into `output_block`, from
# the orbit's four blocks, `inputs` and `supports` by the pattern of the letters on the up and the down fermion of the
# site: the letters of the up word there pick the rows and those of the down word the columns.
function interactionblock!(output_block::AbstractVector{CT}, dsum::PatchworkDiracSum{T,CT}, support::Tuple{T,T},
    site::Int, map, inputs::NTuple{4,Int32}, supports) where {T,CT}

    up, down = support
    _, up_nrest, up_below, _ = gatesites(up, site, site)
    _, down_nrest, down_below, _ = gatesites(down, site, site)
    output_rows = canonicalcount(count_ones(up))
    bit = bitof(T, site)
    for output_down in letterrange(down & bit != 0), output_up in letterrange(up & bit != 0)
        for (input, weight) in map[output_up + 4 * output_down + 1]
            input_up, input_down = input % 4, input ÷ 4
            pattern = letterpattern(input_up, input_down)
            input_index = inputs[pattern]
            if input_index == 0
                continue
            end
            input_support = supports[pattern]
            rows = rowtable(up_nrest, up_below, up_below, output_up, LETTER_NONE, input_up, LETTER_NONE)
            columns = rowtable(down_nrest, down_below, down_below, output_down, LETTER_NONE, input_down, LETTER_NONE)
            addtwosided!(output_block, output_rows, dsum.blocks[input_index], count_ones(input_support[1]),
                count_ones(input_support[2]), rows, columns, CT(weight))
        end
    end
    return output_block
end

# output[o_r, o_c] += weight × s_r × s_c × input[i_r, i_c] for every pair of canonical output rows and input up words
# (o_r, i_r) of `rows` and every pair of output and input down words (o_c, i_c) of `columns`, the input on a support
# of `up_length` up and `down_length` down letters read as the sum keeps it: from the row of i_r, or from the adjoints
# of both words, s_r s_c conj(input[i_r', i_c']).
function addtwosided!(output_block::AbstractVector{CT}, output_rows::Int, input_block::Vector{CT}, up_length::Int,
    down_length::Int, rows::RowTable, columns::RowTable, weight::CT) where {CT}

    input_rows = canonicalcount(up_length)
    adjoint = WORDS.adjoint[down_length + 1]
    adjoint_sign = WORDS.adjoint_sign[down_length + 1]
    @inbounds for c in eachindex(columns.outputs)
        output_offset = output_rows * (columns.outputs[c] - 1)
        input_column = columns.inputs[c]
        factor = weight * columns.signs[c]
        direct_offset = input_rows * (input_column - 1)
        adjoint_offset = input_rows * (adjoint[input_column] - 1)
        column_sign = adjoint_sign[input_column]
        for r in eachindex(rows.output_rows)
            input_row = rows.input_rows[r]
            if input_row > 0
                value = input_block[input_row + direct_offset]
            else
                value = column_sign * conj(input_block[-input_row + adjoint_offset])
            end
            output_block[output_offset + rows.output_rows[r]] += factor * rows.row_signs[r] * value
        end
    end
    return output_block
end
