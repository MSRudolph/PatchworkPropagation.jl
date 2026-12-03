### sampling.jl
##
# Sampling bitstrings from the state a Pauli sum holds, measured in the computational basis, by the chain rule over a
# sampling order: each qubit is drawn from its conditional probability given the outcomes of its context, a set of
# qubits drawn before it. The joint probabilities of the outcomes on a set A of qubits are estimated by the
# quasi-marginal q(x_A) = 2^-|A| Σ_{S ⊆ A} c_{Z_S} (-1)^|x_S|, from the coefficients of the strings of Z alone on the
# subsets of A, those the sum holds, zero for the others. Since these estimates can be negative, the conditional
# probability of the outcome b of a qubit given the outcomes z of its context C is |q(z, b)| / (|q(z, 0)| + |q(z, 1)|),
# and one half when both vanish. A string of Z alone is the last of its patch vector.
#
# The conditional probabilities of a qubit are computed once for every outcome on its context, from the 2^(|C| + 1)
# coefficients on C and the qubit by a Walsh–Hadamard transform, and drawing a bitstring reads one of them per qubit.
# By default the context of a qubit holds the qubits drawn before it that are nearest to it on the graph of the topology
# of the sum, the one drawn first of two equally near, each taken if it makes a patch of the sum with the qubit and the
# qubits taken before it, much as the closure chooses its conditioning qubits.
##
###

# the largest context the tables of conditional probabilities are made for
const MAX_CONTEXT_SIZE = 20

"""
    PatchworkSampler(psum; topology, sampling_order=1:nqubits(psum), context_size=nothing, contexts=nothing)

The contexts and conditional probabilities with which `sample` draws bitstrings from the state `psum` holds, measured
in the computational basis: the qubits are drawn in `sampling_order`, each from its conditional probability given the
outcomes of the qubits of its context, which are drawn before it. They are computed when the sampler is made, and
`sample(sampler, nsamples)` draws with them any number of times; `sample(psum, nsamples)` makes a sampler for one call.

The context of a qubit is chosen from the qubits drawn before it, nearest to it on the graph of the topology first and
the one drawn first of two equally near, each taken if it makes a patch of the sum together with the qubit and the
qubits taken before it, up to `context_size` of them or as many as the patches allow. The topology is that of the sum
or the one given as `topology`, which a sum that keeps none has to be given; `context_size=0` draws every qubit on its
own and needs no topology. Contexts of one's own are given as `contexts`, the context of every qubit as a collection of
qubits drawn before it, and need no topology either; strings of Z they read beyond the patches count as zero.

`probability(sampler, bitstring)` and `logprobability(sampler, bitstring)` give the probability with which the sampler
draws a bitstring and its logarithm.
"""
struct PatchworkSampler
    nqubits::Int
    sampling_order::Vector{Int}
    # the context of every qubit, and its conditional probabilities: the probability of the outcome b given the outcomes
    # of the context at row b + 1 and at the column of those outcomes, the outcome of the j-th qubit of the context in
    # bit j - 1 of the column number counted from 0
    contexts::Vector{Vector{Int}}
    conditionals::Vector{Matrix{Float64}}
end

function PatchworkSampler(psum::PatchworkPauliSum; topology=psum.topology, sampling_order=1:nqubits(psum),
    context_size::Union{Integer,Nothing}=nothing, contexts=nothing)

    order = checkorder(collect(Int, sampling_order), psum.nqubits)

    if contexts === nothing
        if context_size == 0
            contexts = [Int[] for _ in 1:psum.nqubits]
        elseif topology === nothing
            throw(ArgumentError("the nearest contexts are chosen on the graph of a topology; a sum that keeps none " *
                                "needs `topology` or `contexts`"))
        else
            contexts = nearestcontexts(psum, order, topology, something(context_size, psum.nqubits))
        end
    else
        if context_size !== nothing
            throw(ArgumentError("give either `context_size` or `contexts`"))
        end
        contexts = checkcontexts([collect(Int, context) for context in contexts], order)
    end

    conditionals = [conditionaltable(psum, qubit, contexts[qubit]) for qubit in 1:psum.nqubits]
    return PatchworkSampler(psum.nqubits, order, contexts, conditionals)
end

Base.show(io::IO, sampler::PatchworkSampler) = print(io, "PatchworkSampler(nqubits: ", sampler.nqubits,
    ", largest context: ", maximum(length, sampler.contexts; init=0), ")")

"""
    sample([rng,] psum::PatchworkPauliSum, nsamples; topology, sampling_order, context_size, contexts)
    sample([rng,] sampler::PatchworkSampler, nsamples)

Draws `nsamples` bitstrings from the state the sum holds, measured in the computational basis. A bitstring is a
`BitVector` over the qubits, `true` for the outcome 1, the eigenvalue -1 of Z. Random numbers come from `rng`, by
default the global generator.

Given a sum, the bitstrings are drawn with a `PatchworkSampler` made from it and the keywords, which are optional for a
sum that keeps its topology. That sampler is made in every call; to draw from a state several times, make it once and
give it in place of the sum.
"""
sample(psum::PatchworkPauliSum, nsamples::Integer; kwargs...) =
    sample(Random.default_rng(), psum, nsamples; kwargs...)

sample(rng::AbstractRNG, psum::PatchworkPauliSum, nsamples::Integer; kwargs...) =
    sample(rng, PatchworkSampler(psum; kwargs...), nsamples)

sample(sampler::PatchworkSampler, nsamples::Integer) = sample(Random.default_rng(), sampler, nsamples)

function sample(rng::AbstractRNG, sampler::PatchworkSampler, nsamples::Integer)
    bitstrings = [falses(sampler.nqubits) for _ in 1:nsamples]
    for bitstring in bitstrings
        for qubit in sampler.sampling_order
            column = contextoutcomes(bitstring, sampler.contexts[qubit]) + 1
            bitstring[qubit] = rand(rng) < sampler.conditionals[qubit][2, column]
        end
    end
    return bitstrings
end

"""
    logprobability(sampler::PatchworkSampler, bitstring)

The natural logarithm of the probability with which `sampler` draws `bitstring`, a vector of the outcomes of the
qubits, `true` or 1 for the outcome 1: the sum over the qubits of the logarithms of their conditional probabilities.
"""
function logprobability(sampler::PatchworkSampler, bitstring::AbstractVector)
    if length(bitstring) != sampler.nqubits
        throw(ArgumentError("a bitstring of $(length(bitstring)) outcomes for $(sampler.nqubits) qubits"))
    end

    total = 0.0
    for qubit in sampler.sampling_order
        column = contextoutcomes(bitstring, sampler.contexts[qubit]) + 1
        total += log(sampler.conditionals[qubit][Int(bitstring[qubit]) + 1, column])
    end
    return total
end

"""
    probability(sampler::PatchworkSampler, bitstring)

The probability with which `sampler` draws `bitstring`, a vector of the outcomes of the qubits, `true` or 1 for the
outcome 1: the exponential of `logprobability`. For a bitstring of many qubits it loses precision or underflows to
zero, which the logarithm does not.
"""
probability(sampler::PatchworkSampler, bitstring::AbstractVector) = exp(logprobability(sampler, bitstring))

# the outcomes of the qubits of `context`, the j-th in bit j - 1
function contextoutcomes(bitstring::AbstractVector, context::Vector{Int})
    outcomes = 0
    for (j, qubit) in enumerate(context)
        outcomes |= Int(bitstring[qubit]) << (j - 1)
    end
    return outcomes
end


## The contexts

# The context of every qubit: the qubits drawn before it that make a patch with it, nearest to it on the graph of
# `topology` first and the one drawn first of two equally near, each taken if it makes a patch of the sum together with
# the qubit and the qubits taken before it, up to `context_size` of them.
function nearestcontexts(psum::PatchworkPauliSum{T}, order::Vector{Int}, topology, context_size::Integer) where {T}
    neighbours = neighbourlists(psum.nqubits, topology)
    position = invperm(order)
    contexts = Vector{Vector{Int}}(undef, psum.nqubits)
    for qubit in 1:psum.nqubits
        # the qubits drawn before the qubit that share a patch with it
        shared = reduce(|, (psum.cover.patches[patch_index] for patch_index in psum.cover.patches_with[qubit]);
            init=zero(T))
        candidates = [candidate for candidate in qubitsof(shared) if position[candidate] < position[qubit]]

        distances = distancesfrom!(Dict{Int,Int}(), neighbours, qubit, candidates)
        sort!(candidates; by=candidate -> (get(distances, candidate, typemax(Int)), position[candidate]))

        context = Int[]
        held = bitof(T, qubit)
        for candidate in candidates
            if length(context) == context_size
                break
            end
            trial = held | bitof(T, candidate)
            if haskey(psum.cover.index_of, trial)
                push!(context, candidate)
                held = trial
            end
        end
        contexts[qubit] = context
    end
    return contexts
end

# the sampling order has to hold every qubit once
function checkorder(order::Vector{Int}, nqubits::Integer)
    if sort(order) != 1:nqubits
        throw(ArgumentError("the sampling order has to hold each of the $nqubits qubits once"))
    end
    return order
end

# the context of every qubit has to hold distinct qubits drawn before it, at most `MAX_CONTEXT_SIZE` of them
function checkcontexts(contexts::Vector{Vector{Int}}, order::Vector{Int})
    if length(contexts) != length(order)
        throw(ArgumentError("give a context for each of the $(length(order)) qubits"))
    end

    position = invperm(order)
    for (qubit, context) in enumerate(contexts)
        if !allunique(context) || !all(member -> 1 <= member <= length(order), context)
            throw(ArgumentError("the context of qubit $qubit has to hold distinct qubits"))
        end
        if !all(member -> position[member] < position[qubit], context)
            throw(ArgumentError("the context of qubit $qubit holds a qubit drawn after it"))
        end
        if length(context) > MAX_CONTEXT_SIZE
            throw(ArgumentError("the context of qubit $qubit holds more than $MAX_CONTEXT_SIZE qubits"))
        end
    end
    return contexts
end


## The conditional probabilities

# The conditional probabilities of the outcomes of `qubit` given every outcome of its context, as `PatchworkSampler`
# keeps them. The coefficients of the strings of Z on the subsets of the context and the qubit, the qubit in the
# highest bit, give by a Walsh–Hadamard transform 2^(|C| + 1) times the quasi-marginals of all their outcomes.
function conditionaltable(psum::PatchworkPauliSum{T}, qubit::Int, context::Vector{Int}) where {T}
    qubits = [context; qubit]
    noutcomes = 1 << length(context)

    quasimarginals = zeros(1, 2noutcomes)
    for subset in 0:2noutcomes-1
        quasimarginals[subset + 1] = zmoment(psum, subsetmask(T, qubits, subset))
    end
    walshhadamard!(quasimarginals, 2noutcomes)

    conditionals = zeros(2, noutcomes)
    for outcomes in 1:noutcomes
        weight0 = abs(quasimarginals[outcomes])
        weight1 = abs(quasimarginals[noutcomes + outcomes])
        if weight0 + weight1 > 0
            conditionals[1, outcomes] = weight0 / (weight0 + weight1)
            conditionals[2, outcomes] = weight1 / (weight0 + weight1)
        else
            conditionals[:, outcomes] .= 0.5
        end
    end
    return conditionals
end

# the coefficient of the string of Z on the qubits of `mask`, the last of the patch vector of its patch, or zero for a
# string outside the patches
function zmoment(psum::PatchworkPauliSum{T}, mask::T) where {T}
    patch_index = get(psum.cover.index_of, mask, 0)
    if patch_index == 0
        return 0.0
    end
    return Float64(psum.blocks[patch_index][end])
end
