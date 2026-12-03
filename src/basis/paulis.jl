### paulis.jl
##
# Pauli strings are those of PauliPropagation: integers with the letter of qubit q in bits 2q - 2 and 2q - 1, I, X, Y
# and Z as 0, 1, 2 and 3, read and written with `getpauli` and `setpauli`. Within the patch vector of a patch of a Pauli
# sum, where every qubit carries X, Y or Z, a letter has the digit `digitof` gives it, and the string with the digit d_j
# on the j-th qubit q_1 < … < q_w of the patch lies at the offset Σ_j d_j 3^(j - 1) from the start of the patch vector:
# 3^(j - 1) is the place value of q_j. The words of the Dirac basis use the same digits for their letters
# (basis/dirac.jl).
##
###

# the qubits of `candidates` on which the string `term` has a letter, as a mask
function supportmask(term, candidates::T) where {T<:Unsigned}
    support = zero(T)
    for bit in eachbit(candidates)
        if getpauli(term, qubitof(bit)) != 0
            support |= bit
        end
    end
    return support
end

# the qubits among the `nqubits` on which the string `term` has a letter, as a mask of type T
supportmask(::Type{T}, term, nqubits::Integer) where {T} = supportmask(term, fullmask(T, nqubits))

# the letters of `term` on the qubits of `mask` alone
function keepletters(term::TT, mask::Unsigned) where {TT}
    modes = zero(TT)
    for bit in eachbit(mask)
        modes |= TT(3) << (2 * qubitof(bit) - 2)
    end
    return term & modes
end

# the digit of the letter X, Y or Z in the patch vector of a patch, 0, 1 or 2, and the letter of a digit
@inline digitof(pauli::Integer) = Int(pauli) - 1
@inline pauliof(digit::Integer) = digit + 1

# The string `term` with the letters whose digits are those of `number` in base 3 on the qubits of `mask`, the first
# digit on the lowest qubit.
function withdigits(term, mask::Unsigned, number::Int)
    for bit in eachbit(mask)
        term = setpauli(term, pauliof(number % 3), qubitof(bit))
        number ÷= 3
    end
    return term
end


## The layout of a patch vector

# the place value of the qubit `bit` in the patch vector of `patch`: 3 to the number of the patch's qubits below it
@inline placevalue(patch::T, bit::T) where {T} = POW3[count_ones(patch & (bit - one(T))) + 1]

# The offset in the patch vector of `patch` at which the strings with the letters of `term` on the qubits of `mask`
# begin: the digit of each of those letters times the place value of its qubit there.
function letteroffset(patch::T, term, mask::T) where {T}
    offset = 0
    for bit in eachbit(mask)
        offset += digitof(getpauli(term, qubitof(bit))) * placevalue(patch, bit)
    end
    return offset
end

# The offset in the patch vector of `patch` of the letters whose digits are those of `number` in base 3, the first digit
# on the lowest qubit of `mask`; a qubit of `mask` outside the patch takes a digit and adds nothing.
function digitsoffset(patch::T, mask::T, number::Int) where {T}
    offset = 0
    for bit in eachbit(mask)
        if (patch & bit) != 0
            offset += (number % 3) * placevalue(patch, bit)
        end
        number ÷= 3
    end
    return offset
end

# The offsets of `digitsoffset` for every number, 3 to the number of qubits of `mask` of them, into `offsets`.
function digitsoffsets!(offsets::AbstractVector{Int}, patch::T, mask::T) where {T}
    offsets[1] = 0
    count = 1
    for bit in eachbit(mask)
        step = (patch & bit) != 0 ? placevalue(patch, bit) : 0
        for digit in 1:2, number in 1:count
            offsets[digit * count + number] = offsets[number] + digit * step
        end
        count *= 3
    end
    return offsets
end

# the string at `offset` in the patch vector of the patch with the qubits `qubits`, as an integer of type TT
function stringat(::Type{TT}, qubits::Vector{Int}, offset::Integer) where {TT}
    term = zero(TT)
    for qubit in qubits
        term = setpauli(term, pauliof(offset % 3), qubit)
        offset ÷= 3
    end
    return term
end
