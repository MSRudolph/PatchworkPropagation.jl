### paulis.jl
##
# The map of a gate of PauliPropagation on its qubits, a `TransferMap` of PauliPropagation, read off PauliPropagation
# itself by applying the gate, as `propagate!` prepared it for the picture, to each of the 4^k strings on its k qubits;
# for every gate alike.
##
###

const PauliMap{T} = GateMap{T,TransferMap{Int,Float64}}

# the qubits of a gate of PauliPropagation, which keeps them in `qinds` or in `qind`
gatequbits(gate::FrozenGate) = gatequbits(gate.gate)
gatequbits(gate) = hasfield(typeof(gate), :qinds) ? gate.qinds : [gate.qind]

# The local strings with a letter on each qubit of the gate in `patch` and the identity on its other qubits, each with
# the offset in the patch vector of `patch` at which the strings with those letters there begin.
function touchedstrings(::Type{TT}, gate_map::PauliMap{T}, patch::T) where {T,TT}
    touched = patch & gate_map.target_mask
    return ((letters, letteroffset(patch, localterm(TT, gate_map.targets, letters), touched))
            for letters in touchedstrings(gate_map, patch))
end

# The image of the string `term` under `gate` with the parameters `args`, by PauliPropagation's own step on a Pauli sum
# that holds the string alone.
function imageunder(gate, args, term, nqubits::Integer)
    image = PauliSum(nqubits)
    add!(image, term, 1.0)
    cache = PropagationCache(image)
    applytoall!(gate, cache, args...)
    if PropagationBase.requiresmerging(gate, cache)
        merge!(cache)
    end
    return mainsum(cache)
end

# The transfer map of `gate` with its parameters `args` on its qubits, and its transpose, for the strings of `psum`.
# PauliPropagation prepared the gate for the picture, so the map does not read `heisenberg`.
function GateMap(gate, args, psum::PatchworkPauliSum{T,TT}; heisenberg::Bool=false) where {T,TT}
    qubits = sort(unique(gatequbits(gate)))
    nstrings = 4^length(qubits)

    images = [Tuple{Int,Float64}[] for _ in 1:nstrings]
    inputs = [Tuple{Int,Float64}[] for _ in 1:nstrings]
    for input in 0:nstrings-1
        for (term, coeff) in imageunder(gate, args, localterm(TT, qubits, input), psum.nqubits)
            if iszero(coeff)
                continue
            end
            output = localstring(qubits, term)
            push!(images[input + 1], (output, Float64(coeff)))
            push!(inputs[output + 1], (input, Float64(coeff)))
        end
    end
    return PauliMap{T}(qubits, maskof(T, qubits), TransferMap(images), TransferMap(inputs), isimaginary(gate))
end
