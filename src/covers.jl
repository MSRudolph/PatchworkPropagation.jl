### covers.jl
##
# The covers of the sums: the connected sets of a topology, a list of pairs of qubits, fermions or sites numbered from
# 1, as the topologies of PauliPropagation are; the patches of a cover, its sets and all their subsets; and the
# distances on the graph of a topology, by which the closure chooses its conditioning qubits and the sampler the
# qubits of its contexts.
##
###

# the neighbours of every element as masks
function neighbourmasks(::Type{T}, nqubits::Integer, topology) where {T}
    masks = zeros(T, nqubits)
    for (qubit1, qubit2) in topology
        masks[qubit1] |= bitof(T, qubit2)
        masks[qubit2] |= bitof(T, qubit1)
    end
    return masks
end

"""
    connectedpatches(topology, maxsize; nqubits)

All connected sets of at most `maxsize` elements of the graph whose edges are the pairs of `topology`, each as a
vector of elements in increasing order, by default on as many elements as the largest one in `topology`. Each set is
found once, from its lowest element, by the enumeration of Wernicke (ESU).
"""
function connectedpatches(topology, maxsize::Integer; nqubits::Integer=maximum(maximum, topology))
    T = masktype(nqubits)
    neighbours = neighbourmasks(T, nqubits, topology)
    found = T[]

    # the elements at most `lowest` as a mask
    upto(lowest) = bitof(T, lowest + 1) - one(T)

    function extend(set, neighbourhood, extension, lowest, size)
        push!(found, set)
        if size == maxsize
            return
        end

        for bit in eachbit(extension)
            qubit = qubitof(bit)
            extension &= ~bit
            # the neighbours of the element that are neither in the set nor next to it, above the lowest element
            exclusive = neighbours[qubit] & ~set & ~neighbourhood & ~upto(lowest)
            extend(set | bit, neighbourhood | neighbours[qubit], extension | exclusive, lowest, size + 1)
        end
    end

    if maxsize >= 1
        for start in 1:nqubits
            extend(bitof(T, start), neighbours[start], neighbours[start] & ~upto(start), start, 1)
        end
    end
    return [qubitsof(patch) for patch in sort!(found; by=patch -> (count_ones(patch), patch))]
end

# the elements of every set of `sets` have to lie in 1:nelements
function checkelements(nelements::Integer, sets, noun::String)
    for set in sets
        if !all(element -> 1 <= element <= nelements, set)
            throw(ArgumentError("a set has $noun outside 1:$nelements"))
        end
    end
    return sets
end

# Enters the non-empty subsets of `mask` into `found`. The set is closed under subsets after every call, so a subset
# that is already there has all of its own subsets there too and is not descended into.
function insertsubsets!(found::Set{T}, mask::T) where {T}
    if mask == 0 || mask in found
        return found
    end

    push!(found, mask)
    for bit in eachbit(mask)
        insertsubsets!(found, mask & ~bit)
    end
    return found
end

# The patches of a cover of the `nelements` qubits or fermions (`noun`): the sets of `sets` and all their subsets as
# masks of type T, sorted by size and then by mask with the empty patch first; the index of every patch among them; and
# the indices of the patches that hold each element, in increasing order.
struct Patches{T<:Unsigned}
    patches::Vector{T}
    index_of::Dict{T,Int}
    patches_with::Vector{Vector{Int}}
end

function Patches(::Type{T}, nelements::Integer, sets; noun::String) where {T}
    checkelements(nelements, sets, noun)
    found = Set{T}([zero(T)])
    for set in sets
        insertsubsets!(found, maskof(T, set))
    end

    sorted = sort!(collect(found); by=patch -> (count_ones(patch), patch))
    if maximum(count_ones, sorted) > 20
        throw(ArgumentError("a patch of more than 20 $noun is too large"))
    end

    index_of = Dict(patch => patch_index for (patch_index, patch) in enumerate(sorted))
    patches_with = [Int[] for _ in 1:nelements]
    for (patch_index, patch) in enumerate(sorted), bit in eachbit(patch)
        push!(patches_with[qubitof(bit)], patch_index)
    end
    return Patches{T}(sorted, index_of, patches_with)
end

# the neighbours of every element as a list
function neighbourlists(nelements::Integer, topology)
    neighbours = [Int[] for _ in 1:nelements]
    for (element1, element2) in topology
        push!(neighbours[element1], element2)
        push!(neighbours[element2], element1)
    end
    return neighbours
end

# The number of edges on the shortest path between every two elements, typemax(Int) between elements no path joins.
function graphdistances(nelements::Integer, topology)
    neighbours = neighbourlists(nelements, topology)
    distances = fill(typemax(Int), nelements, nelements)
    Threads.@threads for source in 1:nelements
        distancesfrom!(view(distances, :, source), neighbours, source, 1:nelements)
    end
    return distances
end

# The distances from `source` of the elements a breadth-first search reaches until it has reached every element of
# `targets` that a path joins to it, into `distances`: a vector over all elements holding typemax(Int) for those not
# reached, or a dictionary of the elements reached.
function distancesfrom!(distances, neighbours::Vector{Vector{Int}}, source::Int, targets)
    distances[source] = 0
    remaining = count(target -> get(distances, target, typemax(Int)) == typemax(Int), targets)
    queue = [source]
    head = 1
    while head <= length(queue) && remaining > 0
        element = queue[head]
        head += 1
        for neighbour in neighbours[element]
            if get(distances, neighbour, typemax(Int)) == typemax(Int)
                distances[neighbour] = distances[element] + 1
                push!(queue, neighbour)
                if neighbour in targets
                    remaining -= 1
                end
            end
        end
    end
    return distances
end
