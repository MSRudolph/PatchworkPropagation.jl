### paulis.jl
##
# Propagation of a Pauli sum through a circuit of PauliPropagation, prepared for the picture as PauliPropagation
# prepares it for every Pauli sum, each gate applied by its map (gates/paulis.jl) in the step of propagation/engine.jl.
# The kernels here take the strings of a patch in the layout of its patch vector: a slice of a patch, all the strings
# with given letters off some of its qubits, has its 3^n strings at offsets that the lowest of those qubits keep one
# step apart (`addslice!`); a one-qubit gate rotates the triples of strings that differ only on its qubit in place.
# Without `closeset`, a closure closes string by string (closures/paulis.jl), and in the Heisenberg picture always.
##
###

# PauliPropagation prepares the gates for the picture, as for every Pauli sum.
preparecircuit(::PauliCache, circuit, thetas; heisenberg::Bool, closure) =
    PauliPropagation._preparecircuit(circuit, thetas, heisenberg)

# A state is closed by the conditional closure on the topology of its sum, which the cache makes the first time and
# keeps; an operator, and a sum without a topology, are truncated.
function defaultclosure(cache::PauliCache, heisenberg)
    topology = mainsum(cache).topology
    if heisenberg !== false || topology === nothing
        return nothing
    end

    workspace = cache.workspace
    if workspace.default_closure === nothing
        workspace.default_closure = ConditionalClosure(topology)
    end
    return workspace.default_closure
end


## A one-qubit gate in place

inplacegate!(psum::PatchworkPauliSum, patch_index::Int, bit, matrix::Matrix{Float64}) =
    inplacegate!(psum.blocks[patch_index], psum.cover.patches[patch_index], bit, matrix)

# The strings of `patch` that differ only in their letter on the qubit `bit` lie the place value of the qubit apart in
# its patch vector; each three of them, with X, Y and Z there, take in the letter map `matrix`, in place.
function inplacegate!(patch_vector::Vector, patch::T, bit::T, matrix::Matrix{Float64}) where {T}
    step = placevalue(patch, bit)
    @inbounds for base in 0:3step:length(patch_vector)-1
        @simd for index in base+1:base+step
            x = Float64(patch_vector[index])
            y = Float64(patch_vector[index + step])
            z = Float64(patch_vector[index + 2step])
            patch_vector[index] = matrix[1, 1] * x + matrix[1, 2] * y + matrix[1, 3] * z
            patch_vector[index + step] = matrix[2, 1] * x + matrix[2, 2] * y + matrix[2, 3] * z
            patch_vector[index + 2step] = matrix[3, 1] * x + matrix[3, 2] * y + matrix[3, 3] * z
        end
    end
    return patch_vector
end


## The strings a patch takes in

# Every task computes the estimates of the closure in buffers of its own.
pullpatch!(aux_block::Vector, cache::PauliCache, patch_index::Int, gate_map::PauliMap, closure, task::Int) =
    pullpatch!(aux_block, cache.patchwork_sum, patch_index, gate_map, closure, cache.workspace.buffers[task])

# The new coefficients of the strings of the patch `patch_index`, into `aux_patch_vector`: the strings with the letters
# `output` on the gate's qubits the patch holds take in, for each input (input, weight) of `output`, the weight times
# the strings that carry `input` there instead. Those lie on the patch of the patch's other qubits together with the
# qubits of `input`, or outside the patches, where the closure estimates them, by the slices of their closed set or
# string by string, or they are truncated. An input outside the patches on the same qubits as the last one shares its
# closed set, whose coefficients are computed in `buffers`.
function pullpatch!(aux_patch_vector::Vector, psum::PatchworkPauliSum{T,TT}, patch_index::Int, gate_map::PauliMap{T},
    closure, buffers::ClosureBuffers) where {T,TT}

    patch = psum.cover.patches[patch_index]
    free = patch & ~gate_map.target_mask
    outside = gate_map.target_mask & ~patch

    # the closed set of the last strings closed, those on the qubits `closed_set_mask`
    closed_set_mask = zero(T)
    closed_set = nothing

    for (output, output_offset) in touchedstrings(TT, gate_map, patch)
        for (input, weight) in gate_map.transpose[output]
            input_term = localterm(TT, gate_map.targets, input)
            source_mask = free | localsupport(T, gate_map.targets, input)
            source_index = get(psum.cover.index_of, source_mask, 0)

            if source_index != 0
                source_patch = psum.cover.patches[source_index]
                input_offset = letteroffset(source_patch, input_term, source_patch & gate_map.target_mask)
                addslice!(aux_patch_vector, patch, output_offset, weight, psum.blocks[source_index],
                    source_patch, input_offset, free)
            elseif closure !== nothing
                if source_mask != closed_set_mask
                    closed_set = closeset(closure, psum, source_mask, outside, free)
                    closed_set_mask = source_mask
                end
                if closed_set !== nothing
                    addclosedset!(aux_patch_vector, patch, output_offset, weight, psum, closed_set, input_term, free,
                        buffers)
                else
                    closestrings!(aux_patch_vector, psum, patch, output_offset, weight, closure, input_term,
                        qubitsof(outside), free)
                end
            end
        end
    end
    return
end

# new_patch_vector[new_offset + Σ_j d_j p_j] += weight × source_patch_vector[source_offset + Σ_j d_j p′_j] for every
# assignment of digits d_j ∈ {0, 1, 2} to the qubits of `free`, with p_j and p′_j the place values of the j-th of them
# in the patch vectors of `new_patch` and of `source_patch`, which both hold them: the strings with given letters off
# `free` take in the strings with the same letters on `free`. The lowest free qubits that follow one another in both
# patches form a run whose 3^n strings lie one step apart in both patch vectors, which the innermost loop runs through;
# the other free qubits are taken one by one from the highest.
function addslice!(new_patch_vector::Vector, new_patch::T, new_offset::Int, weight::Float64,
    source_patch_vector::Vector, source_patch::T, source_offset::Int, free::T) where {T}

    if free == 0
        new_patch_vector[new_offset + 1] += weight * source_patch_vector[source_offset + 1]
        return
    end

    run, run_length = lowestrun(new_patch, source_patch, free)
    if run == free
        new_step = placevalue(new_patch, lowestbit(free))
        source_step = placevalue(source_patch, lowestbit(free))
        @inbounds @simd for k in 0:run_length-1
            new_patch_vector[new_offset + k * new_step + 1] +=
                weight * source_patch_vector[source_offset + k * source_step + 1]
        end
        return
    end

    bit = highestbit(free)
    new_step = placevalue(new_patch, bit)
    source_step = placevalue(source_patch, bit)
    for digit in 0:2
        addslice!(new_patch_vector, new_patch, new_offset + digit * new_step, weight, source_patch_vector,
            source_patch, source_offset + digit * source_step, free & ~bit)
    end
    return
end

# The lowest qubits of `free` with no qubit of `patch1` or `patch2` between them, as a mask, and the number of their
# strings: in the patch vector of either patch those strings follow one another at the place value of the lowest qubit.
function lowestrun(patch1::T, patch2::T, free::T) where {T}
    run = zero(T)
    nstrings = 1
    last = zero(T)
    for bit in eachbit(free)
        if last != 0 && ((patch1 | patch2) & between(last, bit)) != 0
            break
        end
        run |= bit
        nstrings *= 3
        last = bit
    end
    return run, nstrings
end


## The Heisenberg picture

# In the Heisenberg picture the strings of every patch with the letters `input` on the gate's qubits have, among their
# images (output, weight), strings on sets of qubits that are not patches. Each of these passes its coefficient on,
# times the weight, to the strings the closure estimates it by, into the blocks `estimateblock!` gives.
function pushoutside!(cache::PauliCache{T,TT}, gate_map::PauliMap{T}, closure, estimated::Vector{Int}) where {T,TT}
    psum = cache.patchwork_sum
    for (patch_index, patch) in enumerate(psum.cover.patches)
        if patch & gate_map.target_mask == 0 && leavesuntouched(gate_map)
            continue
        end
        free = patch & ~gate_map.target_mask
        outside_qubits = qubitsof(gate_map.target_mask & ~patch)

        for (input, input_offset) in touchedstrings(TT, gate_map, patch)
            for (output, weight) in mapentries(gate_map.transfer, input)
                if haskey(psum.cover.index_of, free | localsupport(T, gate_map.targets, output))
                    continue
                end
                pushstrings!(cache, patch_index, input_offset, weight, closure,
                    localterm(TT, gate_map.targets, output), outside_qubits, free, estimated)
            end
        end
    end
    return
end

# The strings of the patch `patch_index` at `input_offset` with any letters on `free`, which the gate takes to the
# letters of `output_term` on its qubits outside the patches, each passing `weight` times its coefficient on to the
# strings the closure estimates its image by: the transpose of `closestrings!`.
function pushstrings!(cache::PauliCache{T}, patch_index::Int, input_offset::Int, weight::Float64, closure,
    output_term, outside_qubits::Vector{Int}, free::T, estimated::Vector{Int}) where {T}

    psum = cache.patchwork_sum
    patch = psum.cover.patches[patch_index]
    for number in 0:POW3[count_ones(free) + 1]-1
        value = psum.blocks[patch_index][input_offset + digitsoffset(patch, free, number) + 1]
        if value == 0
            continue
        end
        made = withdigits(output_term, free, number)
        for (term, coefficient) in closure(made, outside_qubits, psum)
            term_patch, term_index = locateinside(psum, term)
            estimateblock!(cache, term_patch, estimated)[term_index] += weight * coefficient * value
        end
    end
    return
end
