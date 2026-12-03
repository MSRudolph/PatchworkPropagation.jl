# Checks that a PatchworkPauliSum propagates through every gate of PauliPropagation: (1) a sum holding every string
# against PauliPropagation's own propagation of a PauliSum, through random circuits of all its gates, parametrized and
# frozen, in the Heisenberg picture and, with the gates PauliPropagation prepares for it, in the Schrödinger picture;
# (2) a sum on the patches of a ring against PauliPropagation's propagation with the strings outside those patches
# truncated after every gate, in both pictures; (3) the conditional closure of Clifford gates, rotations and noise
# channels against a reference that evaluates every string from PauliPropagation's images of whole strings and from
# the definition of the closure.
#
#     julia --project=. test/paulis/gatecheck.jl
using PauliPropagation, Printf, Random
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S
include(joinpath(@__DIR__, "reference.jl"))

const LETTERS = (:X, :Y, :Z)
const CLIFFORDS1 = (:H, :X, :Y, :Z, :SX, :SY, :S)
const CLIFFORDS2 = (:CNOT, :CZ, :ZZpihalf, :SWAP)
const NOISES = (DepolarizingNoise, DephasingNoise, PauliXNoise, PauliYNoise, PauliZNoise,
    PauliPropagation.PauliXDamping, PauliPropagation.PauliYDamping, PauliPropagation.PauliZDamping)

### Random circuits

# A random gate of PauliPropagation on the qubit `qubit1` or the qubits (`qubit1`, `qubit2`), with its parameter or
# nothing; those that PauliPropagation prepares only for the Heisenberg picture with `heisenberg`.
function randomgate(rng, qubit1, qubit2; heisenberg::Bool)
    kinds = [:rotation1, :rotation2, :clifford1, :clifford2, :noise, :frozen]
    if heisenberg
        append!(kinds, [:t, :damping, :transfermap])
    end

    kind = rand(rng, kinds)
    if kind == :rotation1
        return PauliRotation(rand(rng, LETTERS), qubit1), 2π * rand(rng)
    elseif kind == :rotation2
        return PauliRotation([rand(rng, LETTERS), rand(rng, LETTERS)], [qubit1, qubit2]), 2π * rand(rng)
    elseif kind == :clifford1
        return CliffordGate(rand(rng, CLIFFORDS1), [qubit1]), nothing
    elseif kind == :clifford2
        return CliffordGate(rand(rng, CLIFFORDS2), rand(rng, ([qubit1, qubit2], [qubit2, qubit1]))), nothing
    elseif kind == :noise
        return rand(rng, NOISES)(qubit1), 0.4 * rand(rng)
    elseif kind == :frozen
        return PauliRotation([rand(rng, LETTERS), rand(rng, LETTERS)], [qubit1, qubit2], 2π * rand(rng)), nothing
    elseif kind == :t
        return TGate(qubit1), nothing
    elseif kind == :damping
        return AmplitudeDampingNoise(qubit1), 0.4 * rand(rng)
    else
        # the transfer map of a short random circuit on two qubits
        two_qubit_circuit = [CliffordGate(:H, [1]), PauliRotation([:X, :Y], [1, 2]), DepolarizingNoise(2),
            PauliRotation(:Z, 2)]
        return TransferMapGate(totransfermap(2, two_qubit_circuit, [2π * rand(rng), 0.3 * rand(rng), 2π * rand(rng)]),
            [qubit1, qubit2]), nothing
    end
end

function randomcircuit(rng, edges, ngates; heisenberg::Bool)
    circuit = Gate[]
    thetas = Float64[]
    for _ in 1:ngates
        qubit1, qubit2 = rand(rng, edges)
        gate, θ = randomgate(rng, qubit1, qubit2; heisenberg)
        push!(circuit, gate)
        if θ !== nothing
            push!(thetas, θ)
        end
    end
    return circuit, thetas
end

# a random operator on all the strings of the sum, with the identity at 1
function randomize!(rng, psum)
    for patch_vector in psum.blocks
        patch_vector .= 0.6 .* (2 .* rand(rng, length(patch_vector)) .- 1)
    end
    psum.blocks[1][1] = 1
    return psum
end

function topaulisum(psum)
    paulisum = PauliSum(nqubits(psum))
    for (term, coeff) in psum
        add!(paulisum, term, coeff)
    end
    return paulisum
end

# the largest difference between two Pauli sums over the strings of both
function difference(a, b)
    worst = 0.0
    for (term, coeff) in a
        worst = max(worst, abs(coeff - getcoeff(b, term)))
    end
    for (term, coeff) in b
        worst = max(worst, abs(coeff - getcoeff(a, term)))
    end
    return worst
end

### (1) Every string held, (2) the patches as a truncation

const RING = [[(qubit, qubit + 1) for qubit in 1:6]; [(1, 7)]]

function propagationcheck(say)
    rng = Xoshiro(17)
    worst_full, worst_truncated = 0.0, 0.0
    for heisenberg in (true, false), _ in 1:4
        circuit, thetas = randomcircuit(rng, RING[1:4], 40; heisenberg)
        full_sum = randomize!(rng, PatchworkPauliSum(5, [1:5]))
        expected = propagate(circuit, topaulisum(full_sum), thetas; heisenberg, min_abs_coeff=0)
        worst_full = max(worst_full, difference(propagate(circuit, full_sum, thetas; heisenberg), expected))

        circuit, thetas = randomcircuit(rng, RING, 40; heisenberg)
        ring_sum = randomize!(rng, PatchworkPauliSum(7, RING, 3))
        outside(term, coeff) = S.locate(ring_sum, term)[1] == 0
        expected = propagate(circuit, topaulisum(ring_sum), thetas; heisenberg, min_abs_coeff=0,
            customtruncfunc=outside)
        result = propagate(circuit, ring_sum, thetas; heisenberg, closure=nothing)
        worst_truncated = max(worst_truncated, difference(result, expected))
    end
    say("PauliSum: random circuits of every gate of PauliPropagation in both pictures, all strings of 5 qubits held: " *
        @sprintf("largest difference %.2e; ", worst_full) * "the patches of a ring of 7 at ℓ = 3 as a truncation: " *
        @sprintf("%.2e", worst_truncated))
    return max(worst_full, worst_truncated)
end

### (3) The closure

# the x and z masks of a string of PauliPropagation on `nqubits` qubits
function masksof(term, nqubits)
    x_mask, z_mask = UInt64(0), UInt64(0)
    for qubit in 1:nqubits
        pauli = getpauli(term, qubit)
        if pauli == 1 || pauli == 2
            x_mask |= UInt64(1) << (qubit - 1)
        end
        if pauli == 2 || pauli == 3
            z_mask |= UInt64(1) << (qubit - 1)
        end
    end
    return x_mask, z_mask
end

# The patch vectors of the sum after the gate, prepared for the Schrödinger picture, from the patch vectors
# `old_patch_vectors`: every string P takes in the strings Q that agree with it off the gate's qubits, with the
# coefficient of P in PauliPropagation's image of Q, and the value of Q, closed if it lies outside the patches.
function referencegate(psum, old_patch_vectors, gate, args, closure)
    TT = paulitype(psum)
    nqubits = psum.nqubits
    qubits = sort(unique(S.gatequbits(gate)))
    oldvalue(x_mask, z_mask) = valuein(psum, old_patch_vectors, x_mask, z_mask)
    new_patch_vectors = deepcopy(old_patch_vectors)

    for (patch_index, patch) in enumerate(psum.cover.patches), (index, term) in enumerate(S.patchterms(TT, patch))
        total = 0.0
        for letters in 0:4^length(qubits)-1
            input = term
            for (k, qubit) in enumerate(qubits)
                input = setpauli(input, (letters >> (2k - 2)) & 3, qubit)
            end
            coeff = getcoeff(S.imageunder(gate, args, input, nqubits), term)
            if coeff == 0
                continue
            end

            x_mask, z_mask = masksof(input, nqubits)
            value = oldvalue(x_mask, z_mask)
            if value === nothing
                added = [qubit for qubit in qubits if (patch >> (qubit - 1)) & 1 == 0 && getpauli(input, qubit) != 0]
                value = closure === nothing ? 0.0 : closedreference(psum, oldvalue, closure, x_mask, z_mask, [added])
            end
            total += coeff * value
        end
        new_patch_vectors[patch_index][index] = total
    end
    return new_patch_vectors
end

function closurecheck(say)
    rng = Xoshiro(19)
    nqubits = 9
    edges = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1), (4, 7), (7, 8), (8, 9), (2, 8)]
    worst = 0.0
    cases = 0
    for patches in (connectedpatches(edges, 2), connectedpatches(edges, 3), [connectedpatches(edges, 3); [1:6]])
        for closure in (nothing, ConditionalClosure(edges; depth=0), ConditionalClosure(edges; depth=1),
            ConditionalClosure(edges; depth=3), ConditionalClosure(edges; depth=2, keepadded=false))
            psum = randomize!(rng, PatchworkPauliSum(nqubits, patches))
            for _ in 1:4
                qubit1, qubit2 = rand(rng, edges)
                gate, θ = randomgate(rng, qubit1, qubit2; heisenberg=false)
                circuit, thetas = PauliPropagation._preparecircuit([gate], θ === nothing ? nothing : [θ], false)
                prepared, args = only(circuit), Tuple(thetas)
                expected = referencegate(psum, psum.blocks, prepared, args, closure)
                propagate!([gate], psum, θ === nothing ? nothing : [θ]; heisenberg=false, closure)
                worst = max(worst, largest(psum.blocks, expected))
                cases += 1
            end
        end
    end
    say("reference: $cases random gates of PauliPropagation on 1-2 qubits of 9 (ℓ = 2, 3, 3 with a ring of six), " *
        "truncated and closed at depth 0-3 keeping or closing the added qubits: largest difference " *
        @sprintf("%.2e", worst))
    return worst
end

say(line) = (println(line); flush(stdout))
worst = maximum(check(say) for check in (propagationcheck, closurecheck))
say(@sprintf("largest difference over all checks: %.2e", worst))
if worst > 1e-12
    error("a check differs by more than 1e-12")
end
