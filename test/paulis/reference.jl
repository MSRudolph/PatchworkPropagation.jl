# The definitions the checks compare the Pauli sums of PatchworkPropagation against: Pauli strings acting on basis
# states, their products from the matrices, the strings of a sum, and the conditional closure of a branch in the space
# of the outcomes, without the Walsh–Hadamard transforms and the subset sums of the module. Included by check.jl,
# gatecheck.jl and imaginarycheck.jl after `import .PatchworkPropagation as S`.

# The string with the letters `letters` (0, 1, 2 for X, Y, Z) on `qubits` maps the basis state |basis⟩ to
# amplitude × |flipped⟩, with the qubit q at bit q - 1 of the number of a basis state.
function act(basis::Int, qubits, letters)
    flipped = basis
    amplitude = 1.0 + 0.0im
    for (qubit, letter) in zip(qubits, letters)
        bit = (basis >> (qubit - 1)) & 1
        if letter == 0
            flipped ⊻= 1 << (qubit - 1)
        elseif letter == 1
            flipped ⊻= 1 << (qubit - 1)
            amplitude *= bit == 0 ? im : -im
        else
            amplitude *= bit == 0 ? 1 : -1
        end
    end
    return flipped, amplitude
end

# the qubits and letters of the string at `offset` (from 0) in the patch vector of the patch `patch_index`
function stringof(psum, patch_index, offset)
    qubits = S.qubitsof(psum.cover.patches[patch_index])
    letters = Int[]
    for _ in qubits
        push!(letters, offset % 3)
        offset ÷= 3
    end
    return qubits, letters
end

# Pauli products from the matrices: the product of the letters left and right (0 = I, 1 = X, 2 = Y, 3 = Z) is
# phase × letter.
const PAULIS = [ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1]]
const PRODUCT = let table = Matrix{Tuple{ComplexF64,Int}}(undef, 4, 4)
    for left in 0:3, right in 0:3
        product = PAULIS[left+1] * PAULIS[right+1]
        for letter in 0:3, phase in (1, -1, im, -im)
            if product ≈ phase * PAULIS[letter+1]
                table[left+1, right+1] = (phase, letter)
            end
        end
    end
    table
end

# The letter (0 = I, 1 = X, 2 = Y, 3 = Z) of a qubit in the masks `x_mask` and `z_mask` of a string, which hold the
# qubits with X or Y and those with Y or Z.
pauliof(in_x::Bool, in_z::Bool) = in_x ? (in_z ? 2 : 1) : (in_z ? 3 : 0)

# What the conditional closure does with the branch on the qubits `branch_mask` outside the sum: its closed qubits,
# their groups (the closed qubits of one rotation if they make a patch of the sum, single closed qubits otherwise), its
# rest, and the conditioning qubits of every group. `added` holds the qubits that each rotation added to the string,
# one vector per rotation in the order of the rotations.
function referencechoices(psum, closure, branch_mask::T, added) where {T}
    distances = S.graphdistances(psum.nqubits, closure.topology)
    added_qubits = reduce(vcat, added; init=Int[])

    closed = Int[]
    if closure.keepadded
        kept = branch_mask & ~reduce(|, (S.bitof(T, qubit) for qubit in added_qubits); init=zero(T))
        for qubit in added_qubits
            if haskey(psum.cover.index_of, kept | S.bitof(T, qubit))
                kept |= S.bitof(T, qubit)
            else
                push!(closed, qubit)
            end
        end
    else
        closed = copy(added_qubits)
    end

    groups = Vector{Int}[]
    for added_by_rotation in added
        group = sort(intersect(added_by_rotation, closed))
        if isempty(group)
            continue
        end
        group_mask = reduce(|, (S.bitof(T, qubit) for qubit in group))
        if haskey(psum.cover.index_of, group_mask)
            push!(groups, group)
        else
            append!(groups, [[qubit] for qubit in group])
        end
    end
    sort!(groups; by=first)

    rest = branch_mask & ~reduce(|, (S.bitof(T, qubit) for qubit in closed); init=zero(T))
    conditionings = map(groups) do group
        candidates = sort(S.qubitsof(rest); by=qubit -> minimum(distances[qubit, member] for member in group))
        chosen = Int[]
        for qubit in candidates
            if length(chosen) == closure.depth
                break
            end
            if haskey(psum.cover.index_of, reduce(|, (S.bitof(T, other) for other in [chosen; qubit; group])))
                push!(chosen, qubit)
            end
        end
        chosen
    end
    return closed, groups, rest, conditionings
end

# The conditional closure of the branch with the masks `x_mask` and `z_mask` from its definition, in the space of the
# outcomes, with `added` as for `referencechoices`.
function closedreference(psum, oldvalue, closure, x_mask::T, z_mask::T, added) where {T}
    _, groups, rest, conditionings = referencechoices(psum, closure, x_mask | z_mask, added)
    letter(qubit) = pauliof((x_mask >> (qubit - 1)) & 1 == 1, (z_mask >> (qubit - 1)) & 1 == 1)
    # the value of the string with the letters of the branch on `qubits`
    function moment(qubits)
        x_part, z_part = zero(T), zero(T)
        for qubit in qubits
            pauli = letter(qubit)
            if pauli in (1, 2)
                x_part |= S.bitof(T, qubit)
            end
            if pauli in (2, 3)
                z_part |= S.bitof(T, qubit)
            end
        end
        return something(oldvalue(x_part, z_part), NaN)
    end

    union_qubits = unique(reduce(vcat, conditionings; init=Int[]))
    rest_qubits = S.qubitsof(rest)
    total = 0.0
    for outcomes in Iterators.product(fill((1, -1), length(union_qubits))...)
        outcome_of = Dict(zip(union_qubits, outcomes))

        # E[o_R 1{o_U}]
        weight = 0.0
        for picks in Iterators.product(fill((false, true), length(union_qubits))...)
            removed = union_qubits[collect(picks)]
            weight += prod((outcome_of[qubit] for qubit in removed); init=1) * moment(setdiff(rest_qubits, removed))
        end
        weight /= 2^length(union_qubits)

        # Π_B E[o_B | o_{C_B}]
        factor = 1.0
        for (group, conditioning) in zip(groups, conditionings)
            denominator, numerator = 0.0, 0.0
            for picks in Iterators.product(fill((false, true), length(conditioning))...)
                picked = conditioning[collect(picks)]
                χ = prod((outcome_of[qubit] for qubit in picked); init=1)
                denominator += χ * moment(picked)
                numerator += χ * moment([picked; group])
            end
            denominator /= 2^length(conditioning)
            numerator /= 2^length(conditioning)
            factor *= denominator > 1e-9 ? clamp(numerator / denominator, -1.0, 1.0) : moment(group)
        end
        total += factor * weight
    end
    return total
end

# the value of the string with the masks `x_mask` and `z_mask` in the patch vectors `patch_vectors` laid out as those of
# the sum, or nothing outside its patches
function valuein(psum, patch_vectors, x_mask, z_mask)
    term = zero(paulitype(psum))
    for qubit in S.qubitsof(x_mask | z_mask)
        term = setpauli(term, pauliof((x_mask >> (qubit - 1)) & 1 == 1, (z_mask >> (qubit - 1)) & 1 == 1), qubit)
    end

    patch_index, index = S.locate(psum, term)
    return patch_index == 0 ? nothing : Float64(patch_vectors[patch_index][index])
end

# the largest difference between two sets of patch vectors laid out alike
largest(patch_vectors_a, patch_vectors_b) =
    maximum(maximum(abs.(patch_vector_a .- patch_vector_b))
        for (patch_vector_a, patch_vector_b) in zip(patch_vectors_a, patch_vectors_b))
