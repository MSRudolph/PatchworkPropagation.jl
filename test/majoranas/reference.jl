# The definitions the checks compare the Majorana basis of PatchworkPropagation against: Majorana strings acting on
# state vectors through the Jordan–Wigner transformation, the rotations of the gates of MajoranaPropagation, and one
# rotation applied to the strings of a sum one at a time, with the images of MajoranaPropagation, in its own phase,
# without the slices and signs of the module. Included by check.jl after `import .PatchworkPropagation as S`.

### State vectors

# The mode k, γ_f for k = 2f - 1 and γ'_f for k = 2f, on the basis state |basis⟩ with the occupation of fermion f at
# bit f - 1: γ_f = Z_1⋯Z_{f-1} X_f and γ'_f = Z_1⋯Z_{f-1} Y_f with Z = 1 on an empty fermion, so that
# iγ_f γ'_f = 2n_f - 1.
function applymode(basis::Int, mode::Int)
    fermion = (mode + 1) ÷ 2
    occupied = (basis >> (fermion - 1)) & 1 == 1
    amplitude = iseven(count_ones(basis & ((1 << (fermion - 1)) - 1))) ? 1.0 + 0im : -1.0 + 0im
    if iseven(mode)
        amplitude *= occupied ? -im : im
    end
    return basis ⊻ (1 << (fermion - 1)), amplitude
end

# M_MP(V)|basis⟩ = amplitude × |flipped⟩ for MajoranaPropagation's string M_MP(V) = i^(⌊w/2⌋ mod 2) γ_v1 ⋯ γ_vw
function applystring(basis::Int, term::Integer)
    modes = [mode for mode in 1:8sizeof(term) if (term >> (mode - 1)) & 1 == 1]
    amplitude = im^((length(modes) >> 1) & 1)
    for mode in reverse(modes)
        basis, factor = applymode(basis, mode)
        amplitude *= factor
    end
    return basis, amplitude
end

function applystring(ψ::Vector{ComplexF64}, term::Integer)
    image = zero(ψ)
    for basis in 0:length(ψ)-1
        flipped, amplitude = applystring(basis, term)
        image[flipped + 1] += amplitude * ψ[basis + 1]
    end
    return image
end

expectation(ψ::Vector{ComplexF64}, term::Integer) = real(dot(ψ, applystring(ψ, term)))

# the Fock state with the fermions `occupied` filled
function fockvector(nfermions, occupied)
    ψ = zeros(ComplexF64, 2^nfermions)
    ψ[sum((1 << (fermion - 1) for fermion in occupied); init=0) + 1] = 1
    return ψ
end

# ψ ← exp(-iθM/2) ψ, or exp(-θM/2) ψ normalized for an imaginary rotation
function rotate!(ψ::Vector{ComplexF64}, term::Integer, θ::Real; imaginary::Bool=false)
    image = applystring(ψ, term)
    if imaginary
        ψ .= cosh(θ / 2) .* ψ .- sinh(θ / 2) .* image
        ψ ./= LinearAlgebra.norm(ψ)
    else
        ψ .= cos(θ / 2) .* ψ .- im * sin(θ / 2) .* image
    end
    return ψ
end

# The rotations exp(-iθ_k M_MP(V_k)/2) a gate of MajoranaPropagation applies, one after the other, as (V_k, θ_k).
referencerotations(gate::MajoranaRotation, θ, nfermions) = [(gate.ms_int, θ)]
referencerotations(gate::ImaginaryMajoranaRotation, θ, nfermions) = [(gate.ms_int, θ)]

function referencerotations(gate::Union{FermionicRotation,ImaginaryFermionicRotation}, θ, nfermions)
    rotations, coeffs, _ = MajoranaPropagation.getmajoranarotations(gate, nfermions)
    factor = gate isa FermionicRotation ? 2 : 1
    return [(rotation.ms_int, factor * θ * coeff) for (rotation, coeff) in zip(rotations, coeffs)]
end

### The strings of a sum

# the even strings of the sum, patch by patch, as integers, enumerated as all strings with a letter on each fermion
# of the patch and those of odd weight left out
function allstrings(msum)
    TT = S.getinttype(S.nfermions(msum))
    strings = Vector{TT}[]
    for patch in msum.cover.patches
        fermions = S.qubitsof(patch)
        patch_strings = TT[]
        for offset in 0:3^length(fermions)-1
            term = zero(TT)
            for fermion in fermions
                term = S.setpauli(term, offset % 3 + 1, fermion)
                offset ÷= 3
            end
            if iseven(count_ones(term))
                push!(patch_strings, term)
            end
        end
        push!(strings, patch_strings)
    end
    return strings
end

# a sum on the patches of `msum` holding the expectations of the state vector ψ
function statefrom(msum, ψ)
    state = copy(msum)
    for patch_strings in allstrings(state), term in patch_strings
        set!(state, term, expectation(ψ, term))
    end
    set!(state, 0, 1.0)
    return state
end

### One rotation, string by string

# the product M_MP(left) M_MP(right) = phase × M_MP(left ⊻ right) of MajoranaPropagation
function product(left, right, nfermions)
    phase, term = MajoranaPropagation.ms_mult(left, right, nfermions)
    return ComplexF64(phase), term
end

# The sum after the rotation about `generator` (in the phase of MajoranaPropagation) by θ in the Schrödinger picture,
# string by string: each string W of the sum takes in its image U†WU under MajoranaPropagation's own propagation, the
# strings outside the patches truncated.
function referencestep(msum, generator, θ)
    n = S.nfermions(msum)
    TT = S.getinttype(n)
    stepped = copy(msum)
    for patch_strings in allstrings(msum), term in patch_strings
        single = MajoranaSum(Float64, n)
        add!(single, TT(term), 1.0)
        image = propagate!([MajoranaRotation(TT(generator))], single, [θ]; min_abs_coeff=0)

        value = 0.0
        for (image_term, coeff) in image
            value += coeff * getcoeff(msum, image_term)
        end
        set!(stepped, term, value)
    end
    return stepped
end
