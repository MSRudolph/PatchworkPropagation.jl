### cache.jl
##
# The propagation caches of the sums: the sum itself, which `propagate!` propagates in place, and the blocks a gate
# writes its new coefficients into, the patch vectors of the patches or the blocks of the supports it changes. Once the
# gate is done they take the places of the old ones, which the cache keeps as spares for the next gate, by the size of
# their patch or support, which fixes their length (`spareslot`), so that it holds the spares of the gate that changes
# the most. Besides, a cache keeps what its basis needs from gate to gate, its workspace.
##
###

struct PatchworkCache{S<:PatchworkSum,CT,W} <: PropagationBase.AbstractPropagationCache
    patchwork_sum::S
    # the auxiliary blocks of the patches or supports a gate changes, at their indices, into which it writes their new
    # coefficients; which those are; and the spare blocks by the size of their patch or support, from which the
    # auxiliary ones are taken and to which the old ones return
    aux_blocks::Vector{Vector{CT}}
    changed::BitVector
    spares::Vector{Vector{Vector{CT}}}
    workspace::W
end

# What each basis keeps from gate to gate: for Pauli strings the buffers every task computes the estimates of the
# closure in (closures/paulis.jl) and the closure of a state that is given none, once it has been made
# (`defaultclosure`); for Majorana strings nothing; in the Dirac basis the local maps of the gates met so far, by the
# kind of the gate and its angle, the intermediate blocks of every task and the plans of the orbits of the gates met
# so far, by their sites, zero the second for a site (gates/dirac.jl, propagation/diracorbits.jl).
mutable struct PauliWorkspace
    buffers::Vector{ClosureBuffers}
    default_closure::Union{Nothing,ConditionalClosure}
end

struct DiracWorkspace{T,CT}
    maps::Dict{Tuple{Symbol,Float64},Vector{Vector{Tuple{Int,ComplexF64}}}}
    temps::Vector{Vector{CT}}
    orbit_plans::Dict{Tuple{Int,Int},OrbitPlan{T}}
end

workspace(::PatchworkPauliSum) = PauliWorkspace([ClosureBuffers() for _ in 1:Threads.nthreads()], nothing)
workspace(::PatchworkMajoranaSum) = nothing

function workspace(::PatchworkDiracSum{T,CT}) where {T,CT}
    return DiracWorkspace{T,CT}(Dict{Tuple{Symbol,Float64},Vector{Vector{Tuple{Int,ComplexF64}}}}(),
        [CT[] for _ in 1:Threads.nthreads()], Dict{Tuple{Int,Int},OrbitPlan{T}}())
end

const PauliCache{T,TT,CT} = PatchworkCache{PatchworkPauliSum{T,TT,CT},CT,PauliWorkspace}
const MajoranaCache{T,TT,CT} = PatchworkCache{PatchworkMajoranaSum{T,TT,CT},CT,Nothing}
const DiracCache{T,CT} = PatchworkCache{PatchworkDiracSum{T,CT},CT,DiracWorkspace{T,CT}}

# the caches of the sums whose patches hold strings, which propagate alike (propagation/engine.jl)
const PatchCache = Union{PauliCache,MajoranaCache}

"""
    PropagationCache(patchwork_sum)

The cache in which `propagate!` propagates the sum: the sum itself, which it propagates in place, and the blocks a gate
writes the new coefficients of its patches or supports into, which take the place of the old ones once it is done.
"""
function PropagationBase.PropagationCache(patchwork_sum::PatchworkSum)
    nblocks = length(patchwork_sum.blocks)
    return PatchworkCache(patchwork_sum, fill(eltype(patchwork_sum.blocks)(), nblocks), falses(nblocks),
        sparelists(patchwork_sum), workspace(patchwork_sum))
end

PropagationBase.mainsum(cache::PatchworkCache) = cache.patchwork_sum
Base.show(io::IO, cache::PatchworkCache) = print(io, "PropagationCache of ", mainsum(cache))


## The caches as propagation caches of PauliPropagation

nqubits(cache::PauliCache) = mainsum(cache).nqubits
coefftype(cache::PatchworkCache) = coefftype(mainsum(cache))
PropagationBase.numcoefftype(cache::PatchworkCache) = numcoefftype(mainsum(cache))
PropagationBase.termtype(cache::PatchworkCache) = PropagationBase.termtype(mainsum(cache))
PropagationBase._iterate(::PatchworkStorage, cache::PatchworkCache, args...) = iterate(mainsum(cache), args...)

# Every term has one place, so a gate leaves nothing to merge.
PropagationBase.requiresmerging(gate, ::PatchworkCache) = false

function PropagationBase.truncate!(cache::PatchworkCache; min_abs_coeff::Real=1e-10, max_weight::Real=Inf,
    min_rel_coeff=nothing, customtruncfunc=nothing, thread::Bool=true, kwargs...)

    truncate!(mainsum(cache); min_abs_coeff, max_weight, min_rel_coeff, customtruncfunc, thread)
    return cache
end


## The blocks a gate writes

# The slot of the spares of the patch or support `index`, by the size of the patch, or by the numbers of the up and
# the down sites of the support: the patch vectors or blocks of one slot have one length.
spareslot(patchwork_sum::PatchSum, index::Int) = count_ones(patchwork_sum.cover.patches[index]) + 1

function spareslot(dsum::PatchworkDiracSum, index::Int)
    up, down = dsum.cover.supports[index]
    return count_ones(up) * (MAX_WORD_LENGTH + 1) + count_ones(down) + 1
end

# the empty lists of spares of every slot
function sparelists(patchwork_sum::PatchworkSum)
    nslots = maximum(index -> spareslot(patchwork_sum, index), eachindex(patchwork_sum.blocks))
    return [eltype(patchwork_sum.blocks)[] for _ in 1:nslots]
end

# A spare block for the patch or support `index`, or a new one when there is none of its length.
function takespare!(cache::PatchworkCache, index::Int)
    spares = cache.spares[spareslot(mainsum(cache), index)]
    if isempty(spares)
        return similar(mainsum(cache).blocks[index])
    end
    return pop!(spares)
end

# Marks the patches or supports of the lists `lists` as changed by the gate at hand and gives each an auxiliary block.
function markchanges!(cache::PatchworkCache, lists)
    for list in lists, index in list
        if !cache.changed[index]
            cache.changed[index] = true
            cache.aux_blocks[index] = takespare!(cache, index)
        end
    end
    return cache
end

# The block an estimate of the Heisenberg picture writes into for the patch `patch_index`: its auxiliary block, which
# a patch the gate leaves as it is gets the first time, as a copy of its old block, and is listed in `estimated`.
function estimateblock!(cache::PatchworkCache, patch_index::Int, estimated::Vector{Int})
    if !cache.changed[patch_index]
        markchanges!(cache, ((patch_index,),))
        copyto!(cache.aux_blocks[patch_index], mainsum(cache).blocks[patch_index])
        push!(estimated, patch_index)
    end
    return cache.aux_blocks[patch_index]
end

# The auxiliary blocks of the changed patches or supports take the places of their old ones, which become spares.
function exchangeblocks!(cache::PatchworkCache, lists)
    patchwork_sum = mainsum(cache)
    for list in lists, index in list
        if cache.changed[index]
            cache.changed[index] = false
            push!(cache.spares[spareslot(patchwork_sum, index)], patchwork_sum.blocks[index])
            patchwork_sum.blocks[index] = cache.aux_blocks[index]
        end
    end
    return cache
end
