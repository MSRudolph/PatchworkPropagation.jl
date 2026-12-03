### paulis.jl
##
# The conditional closure of Pauli strings: how it closes a set of qubits outside the patches, reading the conditional
# expectations of the outcomes from the propagated sum, and the strings of a patch that take in strings outside the
# patches, closed by the slices of their closed set or one by one.
##
###

# How a conditional closure closes the strings on a set of qubits outside the sum: its rest, the qubits of the set that
# keep their letters; its groups of closed qubits, each as the qubits it is conditioned on and the patches of its
# moments in the state (`momentpatches`); the state their conditional expectations are read from; and the union U of
# the conditioning qubits, in order and as a mask, bit j - 1 of a subset m of U for the j-th qubit of U.
# With o_q the outcome of the letter on q, the value of a string on the set is taken to be E[o_R Π_B E[o_B | o_{C_B}]],
# which is Σ_{m ⊆ U} c_m ⟨the string on the rest without m⟩ with the coefficients of `closurecoefficients!`: they
# follow from the conditional expectations, polynomials γ in the outcomes on C_B read from the state, and depend on the
# letters of the string on the closed qubits and on U alone. So all the strings of a slice with the same letters there
# are estimated by the same slices of the same patches: the slice has a row for every letters on its free qubits of U,
# `rows`, numbered as `digitsoffset` numbers them, and the coefficients of all its rows are computed at once.
struct PauliClosedSet{T,S}
    rest::T
    groups::Vector{Tuple{Vector{Int},Vector{Int}}}
    state::S
    union_qubits::Vector{Int}
    union_mask::T
    rows::T
end

# The buffers a task computes the coefficients of estimates in, which grow to the largest closed set it meets: the
# moments of a group's conditioning qubits, a row per row of the slice and a column per subset, the unconditional
# expectations of the rows and their offsets in a patch vector, the coefficients of a closed set of several groups and
# their products with the next group, and the patches of the rest of a closed set with the offsets of a string's
# letters in them.
mutable struct ClosureBuffers
    numerator::Matrix{Float64}
    denominator::Matrix{Float64}
    coefficients::Matrix{Float64}
    products::Matrix{Float64}
    unconditional::Vector{Float64}
    offsets::Vector{Int}
    rest_indices::Vector{Int}
    rest_offsets::Vector{Int}
end

ClosureBuffers() = ClosureBuffers(zeros(0, 0), zeros(0, 0), zeros(0, 0), zeros(0, 0), Float64[], Int[], Int[], Int[])

# Grows the buffers of the moments and the coefficients to `nrows` rows and `ncolumns` columns, if they are smaller.
function fitbuffers!(buffers::ClosureBuffers, nrows::Int, ncolumns::Int)
    if size(buffers.numerator, 1) < nrows || size(buffers.numerator, 2) < ncolumns
        nrows = max(nrows, size(buffers.numerator, 1))
        ncolumns = max(ncolumns, size(buffers.numerator, 2))
        buffers.numerator = zeros(nrows, ncolumns)
        buffers.denominator = zeros(nrows, ncolumns)
        buffers.coefficients = zeros(nrows, ncolumns)
        buffers.products = zeros(nrows, ncolumns)
        resize!(buffers.unconditional, nrows)
        resize!(buffers.offsets, nrows)
    end
    return buffers
end


## Closing a set of qubits

# The closed set of the conditional closure `closure`, which reads its conditional expectations from the sum.
function closeset(closure::ConditionalClosure, psum::PatchworkPauliSum{T}, set_mask::T, outside_mask::T,
    free::T) where {T}

    rest, closed = closedsplit(closure, psum.cover.index_of, set_mask, outside_mask)

    # the groups of closed qubits, each with its conditioning qubits and the patches of its moments in the state
    group_masks = haskey(psum.cover.index_of, closed) ? [closed] : collect(eachbit(closed))
    groups = map(group_masks) do group_mask
        conditioning = conditioningqubits(closure, psum, rest, group_mask)
        return conditioning, momentpatches(psum, group_mask, conditioning)
    end

    union_qubits = Int[]
    for (conditioning, _) in groups, qubit in conditioning
        if !(qubit in union_qubits)
            push!(union_qubits, qubit)
        end
    end
    union_mask = maskof(T, union_qubits)
    rows = union_mask & free
    return PauliClosedSet(rest, groups, psum, union_qubits, union_mask, rows)
end

# The patches in `state` of the moments of the group of closed qubits `group_mask` with its conditioning qubits: those
# of each subset A of the conditioning qubits, bit j - 1 of A for the j-th, and then those of each A with the group.
function momentpatches(state::PatchworkPauliSum{T}, group_mask::T, conditioning::Vector{Int}) where {T}
    nsubsets = 1 << length(conditioning)
    moment_patches = zeros(Int, 2nsubsets)
    for subset in 0:nsubsets-1
        without = subsetmask(T, conditioning, subset)
        moment_patches[subset + 1] = patchindex(state, without)
        moment_patches[nsubsets + subset + 1] = patchindex(state, without | group_mask)
    end
    return moment_patches
end

# The qubits of the rest `rest` that the group of closed qubits `group_mask` is conditioned on, in the order of their
# distance to the group and then of their number.
function conditioningqubits(closure::ConditionalClosure, psum::PatchworkPauliSum{T}, rest::T, group_mask::T) where {T}
    chosen = conditioningmask(closure, psum.cover.index_of, rest, group_mask, closure.depth)
    return sort!(qubitsof(chosen); by=qubit -> closeddistance(closure, qubit, group_mask))
end

# the estimate of one string, from the closed set of its slice
function (closure::ConditionalClosure)(term, outside, psum::PatchworkPauliSum)
    T = eltype(psum.cover.patches)
    closed_set = closeset(closure, psum, supportmask(T, term, psum.nqubits), maskof(T, outside), zero(T))
    coefficients = closurecoefficients!(ClosureBuffers(), closed_set, term)
    return [(keepletters(term, closed_set.rest & ~subsetmask(T, closed_set.union_qubits, subset)),
             coefficients[1, subset + 1]) for subset in 0:(1 << length(closed_set.union_qubits))-1]
end


## The conditional expectations

# The expansion γ of the conditional expectation of the outcome on a group of closed qubits B given the outcomes on its
# conditioning qubits C, for the letters of `letters` on them, read from the state of `closed_set`:
# E[o_B | o_C] = Σ_{A ⊆ C} γ_A Π_{q ∈ A} o_q, γ_A at A + 1 with bit j - 1 of A for the j-th conditioning qubit. The
# moments of the outcomes on each subset A, ⟨A⟩ without the group's letters and ⟨A ∪ B⟩ with them, read from the
# patches `moment_patches` of the state, give by a Walsh–Hadamard transform of each the weight of every outcome on C and
# the weight of the group's outcome with it; their ratio is the conditional expectation, and the transform back gives
# its expansion γ. Where the outcomes on C have no weight, the unconditional expectation stands in. All the rows of the
# slice are done at once: the moments go into the columns of the `numerator` and `denominator` of `buffers`, a row of
# each for a row of the slice, and γ is the numerator in the end, which is returned.
function conditionalgammas!(buffers::ClosureBuffers, closed_set::PauliClosedSet, moment_patches::Vector{Int}, letters)
    nrows = POW3[count_ones(closed_set.rows) + 1]
    nsubsets = length(moment_patches) ÷ 2
    fitbuffers!(buffers, nrows, nsubsets)
    numerator = view(buffers.numerator, 1:nrows, 1:nsubsets)
    denominator = view(buffers.denominator, 1:nrows, 1:nsubsets)
    unconditional = view(buffers.unconditional, 1:nrows)
    offsets = view(buffers.offsets, 1:nrows)

    for subset in 1:nsubsets
        momentsof!(view(denominator, :, subset), offsets, closed_set, moment_patches[subset], letters)
        momentsof!(view(numerator, :, subset), offsets, closed_set, moment_patches[nsubsets + subset], letters)
    end

    copyto!(unconditional, view(numerator, :, 1))
    walshhadamard!(numerator, nsubsets)
    walshhadamard!(denominator, nsubsets)
    for outcome in 1:nsubsets
        @simd for row in axes(numerator, 1)
            if denominator[row, outcome] > 1e-9 * nsubsets
                numerator[row, outcome] = clamp(numerator[row, outcome] / denominator[row, outcome], -1.0, 1.0)
            else
                numerator[row, outcome] = unconditional[row]
            end
        end
    end
    walshhadamard!(numerator, nsubsets)
    for outcome in 1:nsubsets
        @simd for row in axes(numerator, 1)
            numerator[row, outcome] /= nsubsets
        end
    end
    return numerator
end

# The expectations in the state of `closed_set` of the letters of `letters` on the qubits of its patch `patch_index`,
# one for every row of the slice, with the row's letters on the qubits of the closed set's `rows`, into `moments`; the
# offsets of the rows in the patch vector go into `offsets`.
function momentsof!(moments::AbstractVector, offsets::AbstractVector{Int}, closed_set::PauliClosedSet, patch_index::Int,
    letters)

    patch = closed_set.state.cover.patches[patch_index]
    patch_vector = closed_set.state.blocks[patch_index]
    base = letteroffset(patch, letters, patch & ~closed_set.rows) + 1
    digitsoffsets!(offsets, patch, closed_set.rows)
    for row in eachindex(offsets)
        moments[row] = patch_vector[base + offsets[row]]
    end
    return moments
end

# the index in `state` of the patch `mask` of a moment the closure reads, which the state has to hold
function patchindex(state::PatchworkPauliSum{T}, mask::T) where {T}
    patch_index = get(state.cover.index_of, mask, 0)
    if patch_index == 0
        throw(ArgumentError("the closure reads the moments of the qubits $(qubitsof(mask)), which make no patch of " *
                            "the state it reads"))
    end
    return patch_index
end

# The Walsh–Hadamard transform of the first n columns of `values` in place, every row at once,
# values[:, outcome] ← Σ_subset (-1)^|outcome ∧ subset| values[:, subset].
function walshhadamard!(values::AbstractMatrix{Float64}, n::Integer)
    half = 1
    while half < n
        for base in 0:2half:n-1, low in base+1:base+half
            high = low + half
            @simd for row in axes(values, 1)
                values[row, low], values[row, high] = values[row, low] + values[row, high],
                    values[row, low] - values[row, high]
            end
        end
        half *= 2
    end
    return values
end

# The coefficients c_m of `closed_set` for the letters of `letters` on the closed qubits and on U, over the subsets m of
# U, a row of the matrix for every row of the slice: the conditional expectations of its groups, from their γ,
# multiplied out over the subsets of U, in `buffers`. For one group they are its γ.
function closurecoefficients!(buffers::ClosureBuffers, closed_set::PauliClosedSet, letters)
    if length(closed_set.groups) == 1
        _, moment_patches = closed_set.groups[1]
        return conditionalgammas!(buffers, closed_set, moment_patches, letters)
    end

    nsubsets = 1 << length(closed_set.union_qubits)
    nrows = POW3[count_ones(closed_set.rows) + 1]
    fitbuffers!(buffers, nrows, nsubsets)
    coefficients = view(buffers.coefficients, 1:nrows, 1:nsubsets)
    products = view(buffers.products, 1:nrows, 1:nsubsets)
    fill!(coefficients, 0)
    coefficients[:, 1] .= 1
    for (conditioning, moment_patches) in closed_set.groups
        gamma = conditionalgammas!(buffers, closed_set, moment_patches, letters)
        # the j-th conditioning qubit of the group as a qubit of U
        positions = [findfirst(==(qubit), closed_set.union_qubits) for qubit in conditioning]

        fill!(products, 0)
        for subset in 0:nsubsets-1, group_subset in 0:(1 << length(conditioning))-1
            union_subset = 0
            for (j, position) in enumerate(positions)
                if (group_subset >> (j - 1)) & 1 == 1
                    union_subset |= 1 << (position - 1)
                end
            end
            @views products[:, (subset ⊻ union_subset) + 1] .+=
                coefficients[:, subset + 1] .* gamma[:, group_subset + 1]
        end
        copyto!(coefficients, products)
    end
    return coefficients
end


## The strings a patch takes in from outside the patches

# The strings of `patch` with the letters of `input_term` on the gate's qubits and any letters on its qubits `free`,
# whose other letters lie at `output_offset` in its patch vector, take in `weight` times the slices of their closed
# set.
function addclosedset!(aux_patch_vector::Vector, patch::T, output_offset::Int, weight::Float64,
    psum::PatchworkPauliSum{T}, closed_set::PauliClosedSet{T}, input_term, free::T, buffers::ClosureBuffers) where {T}

    inner = free & ~closed_set.union_mask
    foreachslice(buffers, psum, patch, output_offset, closed_set, input_term,
        free) do row_offset, rest_index, rest_offset, coefficient
        addslice!(aux_patch_vector, patch, row_offset, weight * coefficient, psum.blocks[rest_index],
            psum.cover.patches[rest_index], rest_offset, inner)
    end
    return
end

# Calls f(row_offset, rest_index, rest_offset, coefficient) for every slice of the closed set of the strings of `patch`
# with the letters of `term` on the gate's qubits and any letters on its qubits `free`, whose other letters lie at
# `offset` in its patch vector. For every letters on the qubits of U that are free in the patch, a row at `row_offset`
# in the patch vector of `patch`, and every subset m of U with a coefficient c_m, the slice holds the strings of the
# patch `rest_index` of the rest without m that carry the row's letters, from `rest_offset` in its patch vector. A
# slice runs over the free qubits outside U, which both patches hold. The coefficients are computed in `buffers`.
function foreachslice(f::F, buffers::ClosureBuffers, psum::PatchworkPauliSum{T}, patch::T, offset::Int,
    closed_set::PauliClosedSet{T}, term, free::T) where {F,T}

    # the patches of the rest without each subset of U, which the sum holds: the rest lies in `patch` and the added
    # qubits that keep it inside the sum; and the offsets of the letters of `term` in them
    nsubsets = 1 << length(closed_set.union_qubits)
    rest_indices = resize!(buffers.rest_indices, nsubsets)
    rest_offsets = resize!(buffers.rest_offsets, nsubsets)
    for subset in 1:nsubsets
        rest_index = psum.cover.index_of[closed_set.rest & ~subsetmask(T, closed_set.union_qubits, subset - 1)]
        rest_indices[subset] = rest_index
        rest_patch = psum.cover.patches[rest_index]
        rest_offsets[subset] = letteroffset(rest_patch, term, rest_patch & ~free)
    end

    rows = closed_set.union_mask & free
    coefficients = closurecoefficients!(buffers, closed_set, term)
    for row in 0:POW3[count_ones(rows) + 1]-1
        row_offset = offset + digitsoffset(patch, rows, row)

        for (subset, rest_index) in enumerate(rest_indices)
            coefficient = coefficients[row + 1, subset]
            if coefficient == 0
                continue
            end
            rest_offset = rest_offsets[subset] + digitsoffset(psum.cover.patches[rest_index], rows, row)
            f(row_offset, rest_index, rest_offset, coefficient)
        end
    end
    return
end

# The strings of `patch` with the letters of `input_term` on the gate's qubits, which lie outside the patches, closed
# one by one: for every letters on `free`, the string at the offset of those letters from `output_offset` takes in
# `weight` times the estimate of its input, with the gate's qubits beyond the patch `outside_qubits`.
function closestrings!(aux_patch_vector::Vector, psum::PatchworkPauliSum{T}, patch::T, output_offset::Int,
    weight::Float64, closure, input_term, outside_qubits::Vector{Int}, free::T) where {T}

    for number in 0:POW3[count_ones(free) + 1]-1
        branch = withdigits(input_term, free, number)
        index = output_offset + digitsoffset(patch, free, number) + 1
        for (term, coefficient) in closure(branch, outside_qubits, psum)
            term_patch, term_index = locateinside(psum, term)
            aux_patch_vector[index] += weight * coefficient * psum.blocks[term_patch][term_index]
        end
    end
    return
end
