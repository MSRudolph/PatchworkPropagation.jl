### majoranas.jl
##
# Majorana strings are integers as in MajoranaPropagation: the mode γ_f of fermion f at bit 2f - 2 and the mode γ'_f
# at bit 2f - 1. The two bits of a fermion read as a letter of PauliPropagation, γ, γ' and γγ' as 1, 2 and 3, so that
# the masks, covers and letters of masks.jl, covers.jl and basis/paulis.jl apply to fermions as they do to qubits.
#
# The sum stores the string with the modes v_1 < … < v_w as the Hermitian operator M(V) = i^(w(w-1)/2) γ_v1 ⋯ γ_vw.
# MajoranaPropagation uses i^(⌊w/2⌋ mod 2) instead, which differs from it by the sign `conventionsign`; the functions
# that read or write single coefficients convert, so that a sum gives and takes the coefficients of MajoranaPropagation.
# With this phase a string of γγ' alone is the product of the parities iγ_f γ'_f = 2n_f - 1 of its fermions, and the
# phase of a product M(V) M(X) = i^k M(V ⊻ X) with a string X of even weight factorizes over the fermions X does not
# touch: an odd letter of V, γ or γ', on such a fermion flips its sign if the number of the modes of X below the fermion
# plus (|X| - 2|V ∩ X|)/2 is odd, and an even letter, γγ' or none, leaves it. For X of odd weight the same holds for the
# ratio of two products with strings of the same parity. The kernels apply these signs to whole slices of patch vectors
# (`signedfermions`).
#
# A patch vector holds the strings of even weight of its patch alone, in the even layout: the string with the digits
# d_1, …, d_w of its letters on the fermions f_1 < … < f_w of the patch, 0 for γ, 1 for γ', 2 for γγ', lies at the
# offset read from the top fermion down with the parity p the letters at and below the current fermion must have, 0
# at the top: the digit 2 adds nothing and keeps p, and a digit d of γ or γ' adds the number N_p(j - 1) of strings of
# parity p on the j - 1 fermions below plus d N_{1-p}(j - 1) and flips p. The strings of a parity on the lowest
# fermions of a patch so lie one after the other, in the same order in every patch they are the lowest fermions of.
##
###

# the exponent of i in the phase i^(w(w-1)/2) of a string of weight w
hermitianexponent(weight::Integer) = mod(weight * (weight - 1) ÷ 2, 4)

# The sign s with M(V) = s M_MP(V), for MajoranaPropagation's string M_MP(V) of the same modes: a coefficient c of
# MajoranaPropagation is s c here, and an expectation ⟨M_MP(V)⟩ is s ⟨M(V)⟩.
function conventionsign(term::Integer)
    weight = count_ones(term)
    difference = mod(hermitianexponent(weight) - ((weight >> 1) & 1), 4)
    return difference == 0 ? 1 : -1
end

# The exponent k of the phase of the product M(left) M(right) = i^k M(left ⊻ right): the phases of the three strings
# and the sign of moving the modes of `right` past the modes of `left` above them, the parity of the number of such
# pairs of modes, which MajoranaPropagation counts; whether two strings commute, it tells as well.
function productexponent(left::TT, right::TT) where {TT<:Integer}
    exponent = hermitianexponent(count_ones(left)) + hermitianexponent(count_ones(right)) -
               hermitianexponent(count_ones(left ⊻ right)) +
               2 * MajoranaPropagation.omega_L_mult(left, right, 8 * sizeof(TT))
    return mod(exponent, 4)
end

# the real part of i^k
realpower(exponent::Integer) = (1, 0, -1, 0)[mod(exponent, 4) + 1]

# The fermions of `nfermions` with an odd number of the modes of `term` on fermions below them, as a mask of type T: an
# odd letter on such a fermion flips the sign of a product with `term` (see above).
function oddbelow(::Type{T}, term::Integer, nfermions::Integer) where {T}
    mask = zero(T)
    parity = 0
    for fermion in 1:nfermions
        if parity == 1
            mask |= bitof(T, fermion)
        end
        parity ⊻= count_ones(getpauli(term, fermion)) & 1
    end
    return mask
end

# The fermions whose odd letters flip the sign of the product of a string with `term`, among `fermions`: those with an
# odd number of its modes below them, and all of them if (|term| - 2|V ∩ term|)/2 is odd, given the number of modes
# `common` the fixed part of the string V shares with `term`.
function signedfermions(::Type{T}, term::Integer, common::Integer, fermions::T, nfermions::Integer) where {T}
    signed = oddbelow(T, term, nfermions)
    if isodd((count_ones(term) - 2 * common) ÷ 2)
        signed = ~signed
    end
    return signed & fermions
end

# whether a digit of a patch vector is that of an odd letter, γ or γ', whose sign on a signed fermion is -1
isodddigit(digit::Integer) = digit != 2


## The even layout

# the number of strings of parity p (0 even, 1 odd) with a letter on each of n fermions, (3^n ± 1) / 2, at
# [p + 1, n + 1]
const PARITY_COUNTS = [(POW3[n + 1] + (p == 0 ? 1 : -1) * (iseven(n) ? 1 : -1)) ÷ 2 for p in 0:1, n in 0:length(POW3)-1]

@inline paritycount(parity::Int, nfermions::Int) = PARITY_COUNTS[parity + 1, nfermions + 1]

# the number of even strings with a letter on each fermion of `patch`, the length of its patch vector
evencount(patch::Unsigned) = paritycount(0, count_ones(patch))

# The offset a digit adds for a fermion with `below` fermions of the patch below it, where the letters at and below
# must have the parity `parity`, and the parity the letters below must then have.
@inline function digitoffset(digit::Int, parity::Int, below::Int)
    if digit == 2
        return 0, parity
    end
    return paritycount(parity, below) + digit * paritycount(1 - parity, below), 1 - parity
end

# The offset in the patch vector of `patch` of the even string `term`, whose fermions are those of the patch; with
# `parity`, the offset the letters of `term` on the fermions of `patch` add when they lie below every other fermion of
# a patch and must have that parity.
function stringoffset(patch::T, term, parity::Int=0) where {T}
    offset = 0
    rest = patch
    while rest != 0
        bit = highestbit(rest)
        rest &= ~bit
        added, parity = digitoffset(digitof(getpauli(term, qubitof(bit))), parity, count_ones(rest))
        offset += added
    end
    return offset
end

# the even string at `offset` in the patch vector of `patch`, as an integer of type TT
function evenstringat(::Type{TT}, patch::T, offset::Int) where {TT,T}
    term = zero(TT)
    parity = 0
    rest = patch
    while rest != 0
        bit = highestbit(rest)
        rest &= ~bit
        below = count_ones(rest)
        even_count = paritycount(parity, below)
        if offset < even_count
            digit = 2
        else
            offset -= even_count
            odd_count = paritycount(1 - parity, below)
            digit = offset ÷ odd_count
            offset -= digit * odd_count
            parity = 1 - parity
        end
        term = setpauli(term, pauliof(digit), qubitof(bit))
    end
    return term
end

# the even strings of `patch` in the order of its patch vector
patchstrings(::Type{TT}, patch::Unsigned) where {TT} =
    (evenstringat(TT, patch, offset) for offset in 0:evencount(patch)-1)

