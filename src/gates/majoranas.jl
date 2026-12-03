### majoranas.jl
##
# The map of a gate of MajoranaPropagation on its fermions, up to a sign: the string with the letters b there goes to
# Σ_a M[b → a] times the string with the letters a there instead, times a sign that flips with every odd letter on a set
# of signed fermions (basis/majoranas.jl), which every entry of the map carries.
#
# A rotation exp(-iθG/2) about a Majorana string G of even weight takes a string anticommuting with G through G, with
# one set of signed fermions for all of them; a fermionic rotation of MajoranaPropagation is the product of rotations
# about commuting strings, whose maps are composed into the map of the gate, one entry for every way through the
# rotations with its signed fermions.
##
###

# an entry of a map: the string it comes from or goes to, the weight, and the fermions whose odd letters flip the sign
const MapEntry{T} = Tuple{Int,Float64,T}

# a map of a gate of MajoranaPropagation, its entries at the number of their string plus one
const MajoranaMap{T} = GateMap{T,Vector{Vector{MapEntry{T}}}}

## The map of a rotation

# The transpose of the map of the rotation exp(-iθG/2) about the string G, `generator`, of even weight, given in the
# phase of the sum, on the local strings of the fermions `fermions`, which hold G's: in the Schrödinger picture the
# state ρ goes to UρU†, and a string M anticommuting with G takes in cos θ M - i sin θ M G; in the Heisenberg picture
# an operator O goes to U†OU. With `imaginary`, the Schrödinger picture alone, ρ goes to exp(-θG/2) ρ exp(-θG/2), and
# a string M commuting with G takes in cosh θ M - sinh θ M G. The strings taken through G are signed on the fermions
# `signedfermions` gives, all of them sharing the parity of their overlap with G.
function rotationtranspose(::Type{TT}, fermions::Vector{Int}, generator::TT, θ::Real, nfermions::Integer;
    heisenberg::Bool, imaginary::Bool) where {TT}

    T = masktype(nfermions)
    generator_letters = localstring(fermions, generator)
    signed = signedfermions(T, generator, imaginary ? 0 : 1, fullmask(T, nfermions), nfermions)

    transpose = [MapEntry{T}[] for _ in 1:4^length(fermions)]
    for output in 0:4^length(fermions)-1
        term = localterm(TT, fermions, output)
        anticommutes = isodd(count_ones(term & generator))
        exponent = productexponent(term, generator)

        # the weights of the output itself and of its input through G, as functions of the output
        if imaginary && !anticommutes
            stay, through = cosh(θ), -sinh(θ) * realpower(exponent)
        elseif !imaginary && anticommutes
            stay, through = cos(θ), sin(θ) * realpower(exponent - 1)
        else
            stay, through = 1.0, 0.0
        end
        if heisenberg
            through = -through
        end

        push!(transpose[output + 1], (output, stay, zero(T)))
        if through != 0
            push!(transpose[output + 1], (output ⊻ generator_letters, through, signed))
        end
    end
    return transpose
end

# The transpose of the map of `later` applied after `earlier`: a string takes in, through an entry of `later` and
# then an entry of `earlier`, the product of their weights with the signed fermions of both, those signed twice not
# signed; entries of the same string and signed fermions are merged.
function composetransposes(later::Vector{Vector{MapEntry{T}}}, earlier::Vector{Vector{MapEntry{T}}}) where {T}
    composed = [MapEntry{T}[] for _ in eachindex(later)]
    for output in eachindex(later)
        merged = Dict{Tuple{Int,T},Float64}()
        for (middle, weight, signed) in later[output], (input, earlier_weight, earlier_signed) in earlier[middle + 1]
            key = (input, signed ⊻ earlier_signed)
            merged[key] = get(merged, key, 0.0) + weight * earlier_weight
        end
        for ((input, signed), weight) in sort!(collect(merged); by=first)
            if weight != 0
                push!(composed[output], (input, weight, signed))
            end
        end
    end
    return composed
end

# the map itself from its transpose
function transferof(transpose::Vector{Vector{MapEntry{T}}}) where {T}
    transfer = [MapEntry{T}[] for _ in eachindex(transpose)]
    for output in eachindex(transpose), (input, weight, signed) in transpose[output]
        push!(transfer[input + 1], (output - 1, weight, signed))
    end
    return transfer
end


## The gates of MajoranaPropagation

# The rotations about strings in the phase of the sum with their angles: a rotation about M_MP(V) by θ is one about
# M(V) by s θ, with the sign s of `conventionsign`, and a fermionic rotation exp(-iθO), O = Σ c M_MP(V) without the
# identity, is the product of the rotations about its strings by 2θc, which commute. MajoranaPropagation builds the
# strings of a fermionic rotation from the number of sites, which here is the number of fermions: the sites of
# spinful symbols are pairs of fermions numbered as its own.
rotationsof(gate::MajoranaRotation, θ, nfermions) = [(gate.ms_int, conventionsign(gate.ms_int) * θ)]

rotationsof(gate::ImaginaryMajoranaRotation, θ, nfermions) = [(gate.ms_int, conventionsign(gate.ms_int) * θ)]

function rotationsof(gate::FermionicRotation, θ, nfermions)
    rotations, coeffs, _ = MajoranaPropagation.getmajoranarotations(gate, nfermions)
    return [(rotation.ms_int, 2θ * coeff * conventionsign(rotation.ms_int))
            for (rotation, coeff) in zip(rotations, coeffs)]
end

# exp(-βO/2) as the product of exp(-βcM_MP(V)/2) over the strings of O
function rotationsof(gate::ImaginaryFermionicRotation, β, nfermions)
    rotations, coeffs, _ = MajoranaPropagation.getmajoranarotations(gate, nfermions)
    return [(rotation.ms_int, β * coeff * conventionsign(rotation.ms_int))
            for (rotation, coeff) in zip(rotations, coeffs)]
end

# a frozen gate is its gate with the parameter it holds
GateMap(gate::FrozenGate, args, msum::PatchworkMajoranaSum; heisenberg::Bool) =
    GateMap(gate.gate, (gate.parameter,), msum; heisenberg)

"""
    GateMap(gate, (θ,), msum; heisenberg)

The map of a gate of MajoranaPropagation with the parameter θ on the strings of `msum`, and its transpose: the maps of
the commuting rotations the gate is the product of, composed, in the Schrödinger picture or, with `heisenberg`, the
Heisenberg picture.
"""
function GateMap(gate, args, msum::PatchworkMajoranaSum{T,TT}; heisenberg::Bool) where {T,TT}
    n = nfermions(msum)
    rotations = rotationsof(gate, only(args), n)
    for (generator, _) in rotations
        if generator >> (2n) != 0
            throw(ArgumentError("a gate acts on fermions beyond the $n of the sum"))
        end
    end

    generators = [convert(TT, generator) for (generator, _) in rotations]
    fermions = [fermion for fermion in 1:n if any(getpauli(generator, fermion) != 0 for generator in generators)]
    imaginary = isimaginary(gate)

    transpose = [[(output, 1.0, zero(T))] for output in 0:4^length(fermions)-1]
    for (generator, (_, angle)) in zip(generators, rotations)
        transpose = composetransposes(rotationtranspose(TT, fermions, generator, angle, n; heisenberg, imaginary),
            transpose)
    end
    return MajoranaMap{T}(fermions, maskof(T, fermions), transferof(transpose), transpose, imaginary)
end
