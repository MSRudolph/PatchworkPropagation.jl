### closures.jl
##
# What happens to a string outside the patches or supports of a sum that a gate needs: without a closure it is
# truncated, with one it is closed. A closure estimates such a string Q by strings R the sum holds,
# ⟨Q⟩ ≈ Σ_R c_R ⟨R⟩. In the Schrödinger picture the sum holds a state, and a string Q the gate reads outside takes
# this estimate from the state before the gate. In the Heisenberg picture the sum holds an operator, whose strings
# outside are zero, and a string Q the gate makes outside passes its coefficient on to the strings R of its estimate,
# times c_R: the transpose, so that a closure whose estimates do not depend on the sum gives the same ⟨O⟩ in both
# pictures.
#
# The conditional closure takes the part of Q on the closed qubits, those the gate added beyond the patch, to depend on
# the rest of Q only through its part on the conditioning qubits, the nearest to the closed ones among the rest. Which
# qubits are closed and which condition is chosen here; closures/paulis.jl reads the conditional expectations of their
# outcomes from the state.
#
# A closure is anything that can be called as `closure(term, outside, patchwork_sum)`, a function or a struct with a
# call method: the estimate of the string `term`, which lies outside the patches or supports of the sum, as
# (string, coefficient) pairs, such as a PauliSum, with ⟨term⟩ ≈ Σ coefficient ⟨string⟩ in the coefficients `getcoeff`
# gives, every string an integer as the terms of the sum are: a Pauli string, a Majorana string of MajoranaPropagation
# or a Dirac string. `outside` holds the qubits or fermions of the gate that lie beyond the patch or support the string
# is read for or made from: the string has letters on some of them, those the gate added, and none on the others. With
# this call alone a sum closes string by string. A closure whose estimates have the form of a closed set also defines
# `closeset`, with which a Pauli sum closes all the strings of a slice of a patch at once in the Schrödinger picture,
# much faster; the conditional closure does, for Pauli strings in the Schrödinger picture, where the sum holds the
# state it reads its conditional expectations from.
##
###

"""
    ConditionalClosure(topology; depth=3, keepadded=true)

Closes a string outside the sum by taking its part on the closed qubits to depend on the rest of the string only
through its part on the `depth` qubits of the rest nearest to the closed ones on the graph of `topology` (a list of
pairs), among those that make a patch of the sum together with the closed ones and the ones chosen before them. The
closed qubits are those the gate adds beyond the patch the string comes from.

The outcome of the letters on a group of closed qubits is replaced by its conditional expectation given the outcomes
on the conditioning qubits. A group holds the closed qubits that the gate adds if they make a patch of the sum, and a
single closed qubit otherwise, and different groups are taken to be independent given the rest. The conditional
expectations are read from the propagated sum, which therefore holds a state: the closure closes in the Schrödinger
picture.

With `keepadded`, a qubit that the gate adds to a string and that keeps it inside the sum, taken in increasing order,
stays in the rest; otherwise every added one is closed. `closure(term, outside, psum)` gives the estimate of one
string.
"""
struct ConditionalClosure
    topology::Vector{Tuple{Int,Int}}
    depth::Int
    keepadded::Bool
    # the distances of the qubits on the graph of the topology
    distances::Matrix{Int}
end

function ConditionalClosure(topology; depth::Integer=3, keepadded::Bool=true)
    edges = [(Int(qubit1), Int(qubit2)) for (qubit1, qubit2) in topology]
    distances = graphdistances(maximum(maximum, edges; init=0), edges)
    return ConditionalClosure(edges, Int(depth), keepadded, distances)
end

"""
    closeset(closure, psum, set_mask, outside_mask, free)

How `closure` closes the strings on the qubits `set_mask`, outside the patches of `psum`, read by a gate whose qubits
`outside_mask` lie beyond the patch they are read for, as a closed set, for a closure whose estimates have that form:
it estimates every slice of them, the strings whose letters on the qubits `free` of the set run through every value,
at once. `nothing`, the default, for a closure that closes string by string.
"""
closeset(closure, psum, set_mask, outside_mask, free) = nothing


## The closed and the conditioning qubits

# The rest and the closed qubits of the strings on `set_mask`, outside the patches `index_of`, read by a gate whose
# qubits `outside_mask` lie beyond the patch they are read for, as masks: the qubits the gate added to the patch are
# those beyond it that the strings have letters on; those that keep the strings inside the sum stay in the rest, the
# others are closed.
function closedsplit(rule::ConditionalClosure, index_of, set_mask::T, outside_mask::T) where {T}
    added_mask = outside_mask & set_mask
    closed = added_mask
    if rule.keepadded
        kept = set_mask & ~added_mask
        closed = zero(T)
        for bit in eachbit(added_mask)
            if haskey(index_of, kept | bit)
                kept |= bit
            else
                closed |= bit
            end
        end
    end
    return set_mask & ~closed, closed
end

# The qubits of the rest `rest` that the closed ones `closed` are conditioned on, as a mask, at most `depth`
# of them: the nearest to the closed ones first, then by their number, each if it makes a patch of `index_of` with the
# closed ones and those chosen before it.
function conditioningmask(rule::ConditionalClosure, index_of, rest::T, closed::T, depth::Int) where {T}
    chosen = zero(T)
    held = closed
    candidates = rest
    while count_ones(chosen) < depth && candidates != 0
        # the nearest candidate, the lowest among equals and among those no path joins to the closed ones
        nearest = lowestbit(candidates)
        nearest_distance = typemax(Int)
        for bit in eachbit(candidates)
            distance = closeddistance(rule, qubitof(bit), closed)
            if distance < nearest_distance
                nearest = bit
                nearest_distance = distance
            end
        end
        candidates &= ~nearest
        trial = held | nearest
        if haskey(index_of, trial)
            chosen |= nearest
            held = trial
        end
    end
    return chosen
end

# the distance of a qubit to the nearest of those of `closed`
function closeddistance(rule::ConditionalClosure, qubit::Int, closed::Unsigned)
    distance = typemax(Int)
    for bit in eachbit(closed)
        distance = min(distance, distanceof(rule, qubit, qubitof(bit)))
    end
    return distance
end

# the distance of two qubits on the graph of the topology, unbounded for one it does not hold
function distanceof(rule::ConditionalClosure, qubit1::Int, qubit2::Int)
    if max(qubit1, qubit2) > size(rule.distances, 1)
        return typemax(Int)
    end
    return rule.distances[qubit1, qubit2]
end


## Estimates string by string

# The estimate of the string `term` outside the sum that the closure gives, Σ c ⟨R⟩ over its pairs (R, c), with the
# coefficients `getcoeff` gives; every string R has to lie in the sum.
function closureestimate(closure, term, outside::Vector{Int}, patchwork_sum)
    estimate = zero(coefftype(patchwork_sum))
    for (string, coefficient) in closure(term, outside, patchwork_sum)
        if !holdsstring(patchwork_sum, string)
            throw(ArgumentError("a closure estimates a string by strings outside the sum"))
        end
        estimate += coefficient * getcoeff(patchwork_sum, string)
    end
    return estimate
end

# the place of a string an estimate reads or writes, which has to lie in the sum
function locateinside(patchwork_sum, term)
    block_index, index = locate(patchwork_sum, term)
    if block_index == 0
        throw(ArgumentError("a closure estimates a string by strings outside the sum"))
    end
    return block_index, index
end

# whether the sum holds the string `term`
holdsstring(patchwork_sum, term) = locate(patchwork_sum, term)[1] != 0
