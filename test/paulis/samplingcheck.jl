# Checks of the sampler of PatchworkPropagation: (1) with full contexts, a sum holding every string after a circuit of
# rotations samples the exact distribution |⟨x|ψ⟩|² of the state vector, in a random sampling order, and `probability`
# gives the exponential of `logprobability`; (2) the conditional probabilities of every qubit of a sum on the connected
# sets of at most 3 qubits, closed on the nearest 3, against the quasi-marginals summed directly from the coefficients
# of its strings of Z, for its nearest contexts, for random contexts that reach beyond its patches, and without
# contexts; (3) the nearest contexts against a reference that ranks the earlier qubits by the distance matrix of the
# lattice and tests the sets it builds against the connected sets and their subsets; (4) the probabilities of all
# bitstrings sum to one, and the frequencies of drawn bitstrings agree with them; (5) the topology of the nearest
# contexts: a sum that keeps its topology gives the same samplers without `topology` as with it given, and with a
# chain given in its place the contexts of the reference on the chain; the same state in a sum that keeps none gives
# these samplers with the topology or their contexts given, and an error for nearest contexts without a topology.
#
#     julia --project=. test/paulis/samplingcheck.jl
using PauliPropagation, Printf, Random
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S

const NX, NY = 3, 3
const NQ = NX * NY
const LATTICE = rectangletopology(NX, NY)

# Two steps of the Ising model in a tilted field, frozen rotations with random angles.
function isingcircuit(rng)
    circuit = Gate[]
    for _ in 1:2
        append!(circuit, [PauliRotation(:X, qubit, 0.6 * rand(rng)) for qubit in 1:NQ])
        append!(circuit, [PauliRotation(:Z, qubit, 0.6 * rand(rng)) for qubit in 1:NQ])
        append!(circuit, [PauliRotation([:Z, :Z], [qubit1, qubit2], 0.6 * rand(rng)) for (qubit1, qubit2) in LATTICE])
    end
    return circuit
end

# The state vector of the circuit from |0…0⟩, the outcome of qubit q in bit q - 1 of the index counted from 0. A
# rotation exp(-iθP/2) with P|x⟩ = i^#Y (-1)^|x ∧ z| |x ⊻ x_P⟩, for the masks x_P of X and Y and z of Y and Z.
function statevector(circuit)
    ψ = zeros(ComplexF64, 2^NQ)
    ψ[1] = 1
    for gate in circuit
        flip, phase_mask, nys = 0, 0, 0
        for (symbol, qubit) in zip(gate.gate.symbols, gate.gate.qinds)
            if symbol in (:X, :Y)
                flip |= 1 << (qubit - 1)
            end
            if symbol in (:Y, :Z)
                phase_mask |= 1 << (qubit - 1)
            end
            if symbol == :Y
                nys += 1
            end
        end
        image = zeros(ComplexF64, 2^NQ)
        for basis in 0:2^NQ-1
            sign = isodd(count_ones(basis & phase_mask)) ? -1 : 1
            image[(basis ⊻ flip) + 1] = sign * im^nys * ψ[basis + 1]
        end
        ψ = cos(gate.parameter / 2) .* ψ .- im * sin(gate.parameter / 2) .* image
    end
    return ψ
end

# the bitstring of the outcome `index`, the outcome of qubit q in bit q - 1
bitsof(index::Int) = BitVector([(index >> (qubit - 1)) & 1 == 1 for qubit in 1:NQ])

# The quasi-marginal of the outcomes `outcomes` on `qubits` from the coefficients of the strings of Z on their
# subsets, read with getcoeff, which gives zero for a string outside the patches.
function quasimarginal(psum, qubits, outcomes)
    total = 0.0
    for subset in 0:2^length(qubits)-1
        members = [qubit for (j, qubit) in enumerate(qubits) if (subset >> (j - 1)) & 1 == 1]
        sign = isodd(count(j -> (subset >> (j - 1)) & 1 == 1 && outcomes[j], eachindex(qubits))) ? -1 : 1
        if isempty(members)
            total += sign * getcoeff(psum, 0)
        else
            total += sign * getcoeff(psum, PauliString(NQ, fill(:Z, length(members)), members))
        end
    end
    return total / 2^length(qubits)
end

# The largest difference between the conditional probabilities of `sampler` and those of the quasi-marginals.
function conditionalsdifference(sampler, psum)
    worst = 0.0
    for qubit in 1:NQ
        context = sampler.contexts[qubit]
        for column in 1:2^length(context)
            outcomes = [((column - 1) >> (j - 1)) & 1 == 1 for j in eachindex(context)]
            weights = [abs(quasimarginal(psum, [context; qubit], [outcomes; outcome])) for outcome in (false, true)]
            expected = sum(weights) > 0 ? weights ./ sum(weights) : [0.5, 0.5]
            worst = max(worst, maximum(abs.(sampler.conditionals[qubit][:, column] .- expected)))
        end
    end
    return worst
end

function exactcheck(say)
    rng = Xoshiro(3)
    circuit = isingcircuit(rng)
    exact = propagate!(circuit, zerostate!(PatchworkPauliSum(NQ, [1:NQ])); heisenberg=false)
    probabilities = abs2.(statevector(circuit))

    order = shuffle(rng, 1:NQ)
    position = invperm(order)
    contexts = [[other for other in order if position[other] < position[qubit]] for qubit in 1:NQ]
    sampler = PatchworkSampler(exact; sampling_order=order, contexts)
    worst = maximum(abs(exp(logprobability(sampler, bitsof(index))) - probabilities[index + 1]) for index in 0:2^NQ-1)
    say(@sprintf("full contexts on a sum holding every string of %d qubits against |⟨x|ψ⟩|², random order: %.2e", NQ,
        worst))

    # `probability` against the exponential of `logprobability` and against |⟨x|ψ⟩|²
    direct = [probability(sampler, bitsof(index)) for index in 0:2^NQ-1]
    logarithms = [logprobability(sampler, bitsof(index)) for index in 0:2^NQ-1]
    differences = [maximum(abs.(direct .- exp.(logarithms))), maximum(abs.(direct .- probabilities))]
    say(@sprintf("`probability` against the exponential of `logprobability` %.2e, against |⟨x|ψ⟩|² %.2e",
        differences...))
    return max(worst, maximum(differences))
end

# the patchwork state of the checks: the connected sets of at most 3 qubits, closed on the nearest 3
function patchworkstate()
    circuit = isingcircuit(Xoshiro(3))
    return propagate!(circuit, zerostate!(PatchworkPauliSum(NQ, LATTICE, 3)); heisenberg=false,
        closure=ConditionalClosure(LATTICE))
end

function conditionalscheck(say)
    psum = patchworkstate()
    rng = Xoshiro(5)
    order = shuffle(rng, 1:NQ)
    position = invperm(order)

    nearest = PatchworkSampler(psum; topology=LATTICE, sampling_order=order)
    random_contexts = map(1:NQ) do qubit
        earlier = shuffle(rng, [other for other in 1:NQ if position[other] < position[qubit]])
        return earlier[1:min(length(earlier), rand(rng, 0:4))]
    end
    random = PatchworkSampler(psum; sampling_order=order, contexts=random_contexts)
    independent = PatchworkSampler(psum; context_size=0)

    differences = [conditionalsdifference(sampler, psum) for sampler in (nearest, random, independent)]
    say("conditional probabilities of a sum on the connected sets of at most 3 qubits against the quasi-marginals " *
        @sprintf("of its strings of Z: nearest contexts %.2e, random contexts %.2e, no contexts %.2e", differences...))
    return maximum(differences)
end

# The nearest contexts of the definition: the earlier qubits by the distance matrix of `topology` and then in the order
# they are drawn, each taken if it lies in a connected set of at most ℓ qubits of the lattice together with the qubit
# and those taken before it.
function referencecontexts(order, ℓ, context_size; topology=LATTICE)
    distances = S.graphdistances(NQ, topology)
    connected = connectedpatches(LATTICE, ℓ; nqubits=NQ)
    position = invperm(order)
    return map(1:NQ) do qubit
        earlier = sort([other for other in 1:NQ if position[other] < position[qubit]];
            by=other -> (distances[qubit, other], position[other]))
        context = Int[]
        for other in earlier
            if length(context) == context_size
                break
            end
            if any(set -> issubset([qubit; context; other], set), connected)
                push!(context, other)
            end
        end
        return context
    end
end

function contextcheck(say)
    psum = patchworkstate()
    rng = Xoshiro(7)
    mismatches = 0
    for order in (collect(1:NQ), shuffle(rng, 1:NQ), shuffle(rng, 1:NQ)), context_size in (1, 2, 5)
        sampler = PatchworkSampler(psum; topology=LATTICE, sampling_order=order, context_size)
        mismatches += count(sampler.contexts .!= referencecontexts(order, 3, context_size))
    end
    say("nearest contexts against the reference, three orders and context sizes 1, 2 and 5: $mismatches different")
    return Float64(mismatches)
end

function normalizationcheck(say)
    psum = patchworkstate()
    sampler = PatchworkSampler(psum; topology=LATTICE, sampling_order=shuffle(Xoshiro(11), 1:NQ))
    probabilities = [exp(logprobability(sampler, bitsof(index))) for index in 0:2^NQ-1]
    normalization = abs(sum(probabilities) - 1)

    # the frequencies of drawn bitstrings, in standard deviations from the probabilities: each bitstring expected at
    # least 25 times on its own, the others together
    nsamples = 200_000
    counts = zeros(Int, 2^NQ)
    for bitstring in sample(Xoshiro(13), sampler, nsamples)
        counts[sum(Int(bitstring[qubit]) << (qubit - 1) for qubit in 1:NQ) + 1] += 1
    end
    frequent = nsamples .* probabilities .>= 25
    bins = [[(counts[index], probabilities[index]) for index in findall(frequent)];
            (sum(counts[.!frequent]), sum(probabilities[.!frequent]))]
    deviation = maximum(bins) do (count, probability)
        return abs(count - nsamples * probability) / sqrt(nsamples * probability * (1 - probability))
    end

    say(@sprintf("probabilities of all bitstrings sum to one up to %.2e; ", normalization) *
        @sprintf("%d drawn bitstrings lie within %.2f standard deviations of them", nsamples, deviation))
    if deviation > 5
        error("the drawn bitstrings do not follow their probabilities")
    end
    return normalization
end

# whether two samplers hold the same sampling order, contexts and conditional probabilities
samesampler(sampler1, sampler2) = sampler1.sampling_order == sampler2.sampling_order &&
    sampler1.contexts == sampler2.contexts && sampler1.conditionals == sampler2.conditionals

# whether making a sampler of `psum` with the keywords given is an error
function isrefused(psum; kwargs...)
    try
        PatchworkSampler(psum; kwargs...)
        return false
    catch e
        return e isa ArgumentError
    end
end

function topologycheck(say)
    psum = patchworkstate()
    # the same state in a sum of the same patches that keeps no topology
    listed = copy!(PatchworkPauliSum(NQ, connectedpatches(LATTICE, 3; nqubits=NQ)), psum)
    chain = [(qubit, qubit + 1) for qubit in 1:NQ-1]
    rng = Xoshiro(17)

    different, misplaced, unlike, accepted = 0, 0, 0, 0
    for order in (collect(1:NQ), shuffle(rng, 1:NQ)), context_size in (nothing, 1)
        given = PatchworkSampler(psum; topology=LATTICE, sampling_order=order, context_size)
        different += !samesampler(PatchworkSampler(psum; sampling_order=order, context_size), given)

        # the contexts on the chain are those of the reference and differ from those on the lattice
        other = PatchworkSampler(psum; topology=chain, sampling_order=order, context_size)
        reference = referencecontexts(order, 3, something(context_size, NQ); topology=chain)
        misplaced += other.contexts != reference || other.contexts == given.contexts

        unlike += !samesampler(PatchworkSampler(listed; topology=LATTICE, sampling_order=order, context_size), given)
        unlike += !samesampler(PatchworkSampler(listed; sampling_order=order, contexts=given.contexts), given)
        accepted += !isrefused(listed; sampling_order=order, context_size)
    end
    different += !samesampler(PatchworkSampler(psum), PatchworkSampler(psum; topology=LATTICE))
    different += sample(Xoshiro(19), psum, 1000) != sample(Xoshiro(19), psum, 1000; topology=LATTICE)
    unlike += !samesampler(PatchworkSampler(listed; context_size=0), PatchworkSampler(psum; context_size=0))

    say("samplers on the topology their sum keeps against those given it, two orders, context size 1 and as large " *
        "as the patches allow: $different different; given a chain instead, against the reference on the chain: " *
        "$misplaced different")
    say("samplers of a sum that keeps no topology against those of the sum that does, given the topology, given " *
        "their contexts and without contexts: $unlike different; with nearest contexts and no topology: " *
        "$accepted not refused")
    return Float64(different + misplaced + unlike + accepted)
end

say(line) = (println(line); flush(stdout))
checks = (exactcheck, conditionalscheck, contextcheck, normalizationcheck, topologycheck)
worst = maximum(check(say) for check in checks)
say(@sprintf("largest difference over all checks: %.2e", worst))
if worst >= 1e-12
    error("a check differs by more than 1e-12")
end
