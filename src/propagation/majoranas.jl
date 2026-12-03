### majoranas.jl
##
# Propagation of a sum in the Majorana basis through a circuit of MajoranaPropagation, each gate applied by its map
# (gates/majoranas.jl) in the step of propagation/engine.jl; the strings a gate needs outside the patches are
# truncated or closed string by string by a closure of one's own. The kernels here take the strings of a patch in the
# even layout of its patch vector (basis/majoranas.jl), each string of a slice with the sign of its letters on the
# signed fermions of the map's entry: the fermions of both patches are walked from the top (`addslice!`), and a gate
# on one fermion rotates the two sub-blocks of the strings with γ and with γ' on it in place.
##
###

# MajoranaPropagation reverses the circuit for the Heisenberg picture; the map of every gate takes the picture itself.
# The conditional closure closes Pauli strings alone.
function preparecircuit(::MajoranaCache, circuit, thetas; heisenberg::Bool, closure)
    if closure isa ConditionalClosure
        throw(ArgumentError("the conditional closure closes Pauli strings; a Majorana sum takes a closure of " *
                            "one's own"))
    end
    circuit, thetas = PropagationBase._promotecircandparams(circuit, thetas)
    PropagationBase._checknumberofparams(circuit, thetas)
    if heisenberg
        circuit, thetas = toheisenberg(circuit, thetas)
    end
    return circuit, thetas
end


## A gate on one fermion in place

inplacegate!(msum::PatchworkMajoranaSum, patch_index::Int, bit, matrix::Matrix{Float64}) =
    inplacewalk!(msum.blocks[patch_index], msum.cover.patches[patch_index], bit, matrix, 0, 0)

# The strings of `patch` with γ and with γ' on the fermion `bit`, whose other letters agree, lie in two sub-blocks of
# equal length that follow each other in the even layout; each pair takes in the letter map `matrix`, in place, and
# the strings with γγ' there its weight for γγ'. The fermions above `bit` are walked from the top with every letter.
function inplacewalk!(block::Vector, rest::T, bit::T, matrix::Matrix{Float64}, offset::Int, parity::Int) where {T}
    top = highestbit(rest)
    rest &= ~top
    below = count_ones(rest)
    even_count = paritycount(parity, below)
    odd_count = paritycount(1 - parity, below)

    if top == bit
        if matrix[3, 3] != 1
            @inbounds for k in 1:even_count
                block[offset + k] *= matrix[3, 3]
            end
        end
        base = offset + even_count
        @inbounds @simd for k in 1:odd_count
            first = Float64(block[base + k])
            second = Float64(block[base + odd_count + k])
            block[base + k] = matrix[1, 1] * first + matrix[1, 2] * second
            block[base + odd_count + k] = matrix[2, 1] * first + matrix[2, 2] * second
        end
        return
    end

    inplacewalk!(block, rest, bit, matrix, offset, parity)
    inplacewalk!(block, rest, bit, matrix, offset + even_count, 1 - parity)
    inplacewalk!(block, rest, bit, matrix, offset + even_count + odd_count, 1 - parity)
    return
end


## The strings a patch takes in

pullpatch!(aux_block::Vector, cache::MajoranaCache, patch_index::Int, gate_map::MajoranaMap, closure, task::Int) =
    pullpatch!(aux_block, cache.patchwork_sum, patch_index, gate_map, closure)

# The new coefficients of the strings of the patch `patch_index`, into `aux_block`: the strings with the letters
# `output` on the gate's fermions the patch holds take in, for each input (input, weight, signed) of `output`, the
# weight times the strings that carry `input` there instead, signed by their letters on the signed fermions. Those lie
# on the patch of the patch's other fermions together with the fermions of `input`; outside the patches the closure
# estimates them one by one, or they are truncated.
function pullpatch!(aux_block::Vector, msum::PatchworkMajoranaSum{T,TT}, patch_index::Int, gate_map::MajoranaMap{T},
    closure) where {T,TT}

    cover = msum.cover
    patch = cover.patches[patch_index]
    free = patch & ~gate_map.target_mask
    fermions = gate_map.targets

    for output in touchedstrings(gate_map, patch)
        output_term = localterm(TT, fermions, output)
        for (input, weight, signed_mask) in gate_map.transpose[output + 1]
            source_index = get(cover.index_of, free | localsupport(T, fermions, input), 0)
            if source_index != 0
                addslice!(aux_block, patch, output_term, msum.blocks[source_index], cover.patches[source_index],
                    localterm(TT, fermions, input), free, signed_mask & free, weight)
            elseif closure !== nothing
                closestrings!(aux_block, msum, patch, output_term, localterm(TT, fermions, input), free,
                    signed_mask & free, weight, closure, qubitsof(gate_map.target_mask & ~patch))
            end
        end
    end
    return
end

# target[…] += weight × σ × source[…] over the even strings of `target_patch` with the letters of `target_term` off the
# fermions `free` and any letters on them, each taking in the string of `source_patch` with the letters of
# `source_term` off `free` and the same letters on `free`, σ the product of the signs of its letters on the fermions
# `signed` ⊆ `free`. The fermions of both patches are walked from the top with the offsets and parities of the even
# layout of either: a fixed fermion above a free one adds the offset of its letter, the fixed fermions below every free
# one add theirs at once, with the parity the free letters leave them, and a free fermion branches over its letters,
# the lowest over those that give the free letters the parity of the fixed ones, so that the strings are even. Once
# only free fermions are left in both patches with no fermion below them, their strings of the parity at hand lie one
# after the other in both patch vectors, and the innermost loop runs over them, with one sign for all of them if all
# of them are signed.
function addslice!(target::Vector, target_patch::T, target_term, source::Vector, source_patch::T, source_term,
    free::T, signed::T, weight::Float64) where {T}

    # with no free fermion the fixed letters are the whole string, which the patch holds only if it is even
    needed = count_ones(target_term) & 1
    if free == 0 && needed == 1
        return
    end
    walkslice!(target, source, target_patch, source_patch, target_term, source_term, free, signed, weight, needed,
        0, 0, 0, 0, 0, 0)
    return
end

function walkslice!(target::Vector, source::Vector, target_patch::T, source_patch::T, target_term, source_term,
    free::T, signed::T, weight::Float64, needed::Int, target_offset::Int, source_offset::Int, target_parity::Int,
    source_parity::Int, target_extra::Int, source_extra::Int) where {T}

    while true
        remaining = target_patch | source_patch
        if remaining == 0
            @inbounds target[target_offset + 1] += weight * source[source_offset + 1]
            return
        end

        fixed = remaining & ~free
        if fixed != 0 && (free == 0 || highestbit(fixed) < lowestbit(free))
            # the fixed fermions left lie below every free one: their letters have the parity the free letters leave,
            # and they stay counted below the free fermions
            target_fixed = target_patch & ~free
            source_fixed = source_patch & ~free
            target_offset += stringoffset(target_fixed, target_term, target_parity ⊻ needed)
            source_offset += stringoffset(source_fixed, source_term, source_parity ⊻ needed)
            target_extra += count_ones(target_fixed)
            source_extra += count_ones(source_fixed)
            target_patch &= free
            source_patch &= free
            continue
        end

        if remaining == free && (signed == 0 || signed == free) &&
           ((target_extra == 0 && source_extra == 0) || count_ones(free) <= MAX_TABLE_RUN)
            # the strings of the free fermions with the parity needed, one after the other in both patch vectors when
            # no fermion lies below them, else at the offsets of their tables
            factor = (signed != 0 && needed == 1) ? -weight : weight
            if target_extra == 0 && source_extra == 0
                count = paritycount(needed, count_ones(free))
                @inbounds @simd for k in 1:count
                    target[target_offset + k] += factor * source[source_offset + k]
                end
            else
                nfree = count_ones(free)
                target_offsets = runoffsets(nfree, target_parity, needed, target_extra)
                source_offsets = runoffsets(nfree, source_parity, needed, source_extra)
                @inbounds for k in eachindex(target_offsets)
                    target[target_offset + target_offsets[k] + 1] +=
                        factor * source[source_offset + source_offsets[k] + 1]
                end
            end
            return
        end

        bit = highestbit(remaining)
        in_target = target_patch & bit != 0
        in_source = source_patch & bit != 0
        target_patch &= ~bit
        source_patch &= ~bit
        target_below = count_ones(target_patch & (bit - one(T))) + target_extra
        source_below = count_ones(source_patch & (bit - one(T))) + source_extra

        if free & bit != 0
            free &= ~bit
            letter_signed = signed & bit != 0
            signed &= ~bit
            for digit in 0:2
                odd = isodddigit(digit)
                if free == 0 && odd != (needed == 1)
                    continue
                end
                digit_weight = (letter_signed && odd) ? -weight : weight
                target_added, next_target_parity = digitoffset(digit, target_parity, target_below)
                source_added, next_source_parity = digitoffset(digit, source_parity, source_below)
                walkslice!(target, source, target_patch, source_patch, target_term, source_term, free, signed,
                    digit_weight, odd ? 1 - needed : needed, target_offset + target_added,
                    source_offset + source_added, next_target_parity, next_source_parity, target_extra,
                    source_extra)
            end
            return
        end

        fermion = qubitof(bit)
        if in_target
            added, target_parity = digitoffset(digitof(getpauli(target_term, fermion)), target_parity, target_below)
            target_offset += added
        end
        if in_source
            added, source_parity = digitoffset(digitof(getpauli(source_term, fermion)), source_parity, source_below)
            source_offset += added
        end
    end
end


## The offsets of the strings of a run of free fermions

# The longest run of free fermions whose strings are gathered over a table; the top fermion of a longer run branches.
const MAX_TABLE_RUN = 8

# The offsets, in the patch vector of a patch, of the strings of `nfree` free fermions with letters of parity `needed`
# that lie above `extra` fermions of the patch with fixed letters, from the offset of the top free fermion with the
# parity `parity` the letters at and below it must have: the strings in the order the walk branches, by their first
# letters on the top fermion, the fixed letters below counted in the place of every free one but adding nothing. The
# tables are made once and shared by the threads (threads.jl), at [nfree + 1, parity + 1, needed + 1, extra + 1].
const RUN_OFFSETS = Array{Union{Nothing,Vector{Int}}}(nothing, MAX_TABLE_RUN + 1, 2, 2, 21)

function runoffsets(nfree::Int, parity::Int, needed::Int, extra::Int)
    offsets = memoized!(RUN_OFFSETS, CartesianIndex(nfree + 1, parity + 1, needed + 1, extra + 1)) do
        made = Int[]
        fillrunoffsets!(made, nfree, parity, needed, extra, 0)
        return made
    end
    return offsets::Vector{Int}
end

function fillrunoffsets!(offsets::Vector{Int}, nfree::Int, parity::Int, needed::Int, extra::Int, offset::Int)
    if nfree == 0
        push!(offsets, offset)
        return
    end
    for digit in 0:2
        odd = isodddigit(digit)
        if nfree == 1 && odd != (needed == 1)
            continue
        end
        added, next_parity = digitoffset(digit, parity, nfree - 1 + extra)
        fillrunoffsets!(offsets, nfree - 1, next_parity, odd ? 1 - needed : needed, extra, offset + added)
    end
    return
end


## Closures string by string

# The strings of `patch` with the letters of `output_term` on the gate's fermions, whose inputs with the letters of
# `input_term` there lie outside the patches, closed one by one: every even string with any letters on `free` takes
# in `weight` times its sign on `signed` times the closure's estimate of its input, which is in the coefficients of
# MajoranaPropagation and so takes the sign of `conventionsign` into the phase of the sum.
function closestrings!(aux_block::Vector, msum::PatchworkMajoranaSum{T}, patch::T, output_term, input_term, free::T,
    signed::T, weight::Float64, closure, outside_fermions::Vector{Int}) where {T}

    for number in 0:POW3[count_ones(free) + 1]-1
        output = withdigits(output_term, free, number)
        if isodd(count_ones(output))
            continue
        end
        input = keepletters(output, free) | input_term
        estimate = closureestimate(closure, input, outside_fermions, msum)
        aux_block[stringoffset(patch, output) + 1] += weight * lettersign(output, signed) * conventionsign(input) *
                                                       estimate
    end
    return
end

# In the Heisenberg picture the strings of every patch with the letters `input` on the gate's fermions have, among
# their images (output, weight, signed), strings on sets of fermions that are not patches. Each of these passes its
# coefficient on, times the weight and its sign, to the strings the closure estimates it by, into the blocks
# `estimateblock!` gives.
function pushoutside!(cache::MajoranaCache{T,TT}, gate_map::MajoranaMap{T}, closure,
    estimated::Vector{Int}) where {T,TT}

    msum = cache.patchwork_sum
    for (patch_index, patch) in enumerate(msum.cover.patches)
        if patch & gate_map.target_mask == 0 && leavesuntouched(gate_map)
            continue
        end
        free = patch & ~gate_map.target_mask
        outside_fermions = qubitsof(gate_map.target_mask & ~patch)

        for input in touchedstrings(gate_map, patch)
            input_term = localterm(TT, gate_map.targets, input)
            for (output, weight, signed_mask) in gate_map.transfer[input + 1]
                if haskey(msum.cover.index_of, free | localsupport(T, gate_map.targets, output))
                    continue
                end
                pushstrings!(cache, patch_index, input_term, localterm(TT, gate_map.targets, output), free,
                    signed_mask & free, weight, closure, outside_fermions, estimated)
            end
        end
    end
    return
end

# The even strings of the patch `patch_index` with the letters of `input_term` on the gate's fermions and any letters
# on `free`, which the gate takes to the letters of `output_term` there, outside the patches, each passing `weight`
# times its sign on `signed` times its coefficient on to the strings the closure estimates its image by: the
# transpose of `closestrings!`.
function pushstrings!(cache::MajoranaCache{T}, patch_index::Int, input_term, output_term, free::T, signed::T,
    weight::Float64, closure, outside_fermions::Vector{Int}, estimated::Vector{Int}) where {T}

    msum = cache.patchwork_sum
    patch = msum.cover.patches[patch_index]
    for number in 0:POW3[count_ones(free) + 1]-1
        input = withdigits(input_term, free, number)
        if isodd(count_ones(input))
            continue
        end
        value = msum.blocks[patch_index][stringoffset(patch, input) + 1]
        if value == 0
            continue
        end
        made = keepletters(input, free) | output_term
        passed = weight * lettersign(input, signed) * conventionsign(made) * value
        for (term, coefficient) in closure(made, outside_fermions, msum)
            term_patch, term_index = locateinside(msum, term)
            estimateblock!(cache, term_patch, estimated)[term_index] += passed * coefficient * conventionsign(term)
        end
    end
    return
end

# the sign of the odd letters, γ or γ', of `term` on the fermions `signed`
function lettersign(term, signed::Unsigned)
    sign = 1
    for bit in eachbit(signed)
        if isodd(count_ones(getpauli(term, qubitof(bit))))
            sign = -sign
        end
    end
    return sign
end
