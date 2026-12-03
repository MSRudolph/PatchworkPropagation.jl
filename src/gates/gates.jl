### gates.jl
##
# A gate acts on the strings on its qubits or fermions, its targets, alone: it takes the string with the letters b
# there, whatever lies on the others, to Σ_a M[b → a] times the string with the letters a there instead, for Majorana
# strings also times a sign. This is the gate's transfer map on its targets. A sum reads the map backwards: every string
# with the letters a takes in Σ_b M[b → a] times the strings with the letters b, so it keeps the transpose of the map as
# well. The maps of the gates of PauliPropagation are read off PauliPropagation in gates/paulis.jl, those of the gates
# of MajoranaPropagation, with their signs, are made in gates/majoranas.jl; the Dirac basis applies its gates by
# local maps of its own (gates/dirac.jl).
#
# A string on the gate's targets is numbered as a string of PauliPropagation on them alone: the letter on the j-th
# target, in increasing order, in bits 2j - 2 and 2j - 1. Both maps are indexed by that number.
##
###

struct GateMap{T,M}
    # the targets of the gate in increasing order and as a mask
    targets::Vector{Int}
    target_mask::T
    # transfer: the strings a and the weights M[b → a] in the image of every string b; transpose: the strings b and the
    # weights M[b → a] whose images hold every string a
    transfer::M
    transpose::M
    # whether the gate is imaginary, so that the identity changes and the sum is normalized after it
    imaginary::Bool
end

# the local string `letters` on the targets `targets` as a string of the sum, of its integer type TT, with no letter
# elsewhere
function localterm(::Type{TT}, targets::Vector{Int}, letters::Int) where {TT}
    term = zero(TT)
    for (j, target) in enumerate(targets)
        term = setpauli(term, (letters >> (2j - 2)) & 3, target)
    end
    return term
end

# the number of the local string that `term` has on the targets `targets`
localstring(targets::Vector{Int}, term) =
    sum(Int(getpauli(term, target)) << (2j - 2) for (j, target) in enumerate(targets); init=0)

# the targets of `targets` on which the local string `letters` has a letter, as a mask
function localsupport(::Type{T}, targets::Vector{Int}, letters::Int) where {T}
    support = zero(T)
    for (j, target) in enumerate(targets)
        if (letters >> (2j - 2)) & 3 != 0
            support |= bitof(T, target)
        end
    end
    return support
end

# the entries of a map at the local string `letters`; a `TransferMap` of PauliPropagation counts its strings from 0
mapentries(map::TransferMap, letters::Int) = map[letters]
mapentries(map::Vector, letters::Int) = map[letters + 1]

# The local strings with a letter on each target of the gate in `patch` and none on its other targets, in increasing
# order.
function touchedstrings(gate_map::GateMap{T}, patch::T) where {T}
    touched = patch & gate_map.target_mask
    return (touchedletters(gate_map.target_mask, touched, number) for number in 0:POW3[count_ones(touched) + 1]-1)
end

# The local string with the letters whose digits are those of `number` in base 3 on the targets `touched` of the gate
# with the targets `target_mask`, the first digit on the lowest, and none on its other targets.
function touchedletters(target_mask::T, touched::T, number::Int) where {T}
    letters = 0
    for bit in eachbit(touched)
        position = count_ones(target_mask & (bit - one(T)))
        letters |= pauliof(number % 3) << (2position)
        number ÷= 3
    end
    return letters
end

# Whether the gate leaves a patch that shares no target with it as it is: its strings have the identity on the gate's
# targets, which then goes to nothing but itself and takes in nothing but itself, and the gate is not imaginary, after
# which the sum is normalized.
leavesuntouched(gate_map::GateMap) =
    !gate_map.imaginary && staysalone(gate_map.transfer) && staysalone(gate_map.transpose)

function staysalone(map)
    entries = mapentries(map, 0)
    return length(entries) == 1 && entries[1][1] == 0 && entries[1][2] == 1
end

# The weights M[b → a] of a gate on one target among its three letters, at row a and column b, the letters numbered 1
# to 3; a gate on one fermion signs no fermion.
function lettermatrix(gate_map::GateMap)
    matrix = zeros(3, 3)
    for output in 1:3
        for entry in mapentries(gate_map.transpose, output)
            matrix[output, entry[1]] = entry[2]
        end
    end
    return matrix
end

# whether a gate is imaginary: PauliPropagation and MajoranaPropagation normalize after an imaginary rotation, by the
# coefficient of the identity
isimaginary(gate) = gate isa Union{ImaginaryPauliRotation,ImaginaryMajoranaRotation,ImaginaryFermionicRotation} ||
                    (gate isa FrozenGate && isimaginary(gate.gate))
