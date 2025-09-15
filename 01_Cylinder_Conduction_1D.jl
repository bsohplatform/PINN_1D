module Cylinder_Conduction_1D

include("02_Solid_Properties.jl")

using .Solid_Properties

export Cylinder_FVM

struct numerical_params
    r_i::Vector{Float64}
    r_j::Vector{Float64}
    dV_l::Vector{Float64}
    dV_r::Vector{Float64}
    AsL::Float64
    AsR::Float64
    dt::Float64
    t_i::Vector{Float64}
end

struct state_params
    T_i::Vector{Float64}
    ρcp_i::Vector{Float64}
    k_j::Vector{Float64}
end

function Cylinder_FVM(r_in, r_out, simtime, T_ini, N_r, N_t)
    # time_steps
    dt = simtime/(N_t-1)
    t_i = [ (i-1)*dt for i in 1:N_t ]


    # 격자 생성
    dr = (r_out - r_in) / (N_r-1)
    r_i = [r_in + (i-1)*dr for i in 1:N_r]
    r_j = [0.5*(r_i[i]+r_i[i+1]) for i in 1:N_r-1]

    # 체적 계산
    dV_l = [π * (r_j[i]^2 - r_i[i]^2) for i in 1:N_r-1]
    dV_r = [π * (r_i[i+1]^2 - r_j[i]^2) for i in 1:N_r-1]

    # 면적 계산
    AsL = 2*π*r_in
    AsR = 2*π*r_out
    num = numerical_params(r_i, r_j, dV_l, dV_r, AsL, AsR, dt, t_i)

    # 초기 온도 설정
    T_i = fill(T_ini, N_r)
    ρcp_i = [density_calc(Val(:Concrete), T_i[i])*heat_capacity_calc(Val(:Concrete), T_i[i]) for i in 1:N_r]
    k_j = [thermal_conductivity_calc(Val(:Concrete), 0.5*(T_i[i]+T_i[i+1])) for i in 1:N_r-1]
    
    state = state_params(T_i, ρcp_i, k_j)
    return num, state
end

function Cylinder_FVM(num::numerical_params, state::state_params; q_fix = 0.0, θ1=0.5)

    θ2 = 1/θ1-1.0

    (; r_i, r_j, dV_l, dV_r, AsL, AsR, dt, t_i) = num
    (; T_i, ρcp_i, k_j) = state

    ξ = 2*π

    wi = length(r_i)
    T_profile = zeros(wi, length(t_i))
    T_profile[:,1] = T_i
    C_mat = zeros(length(r_i), length(r_i))
    f_src = zeros(length(r_i))


    for j in 2:length(t_i)
        fill!(C_mat, 0.0)
        fill!(f_src, 0.0)
        for i in 2:wi-1; x = r_i[i]
            C_mat[i,i-1] = -θ1*ξ*k_j[i-1]*r_j[i-1]/(x-r_i[i-1])
            ai = C_mat[i,i-1]
            C_mat[i,i+1] = -θ1*ξ*k_j[i]*r_j[i]/(r_i[i+1]-x)
            ci = C_mat[i,i+1]
            C_mat[i,i] = ξ*ρcp_i[i]*(dV_l[i]+dV_r[i-1])/dt-ai-ci

            f_src[i] = ξ*ρcp_i[i-1]*(dV_l[i]+dV_r[i-1])/dt*T_i[i]
            f_src[i] += θ2*(-ai*T_i[i-1]+(ai+ci)*T_i[i]-ci*T_i[i+1])
        end

        C_mat[1,2] = -θ1*ξ*k_j[1]*r_j[1]/(r_i[2]-r_i[1])
        C_mat[1,1] = ξ*(ρcp_i[1]*dV_l[1])/dt-C_mat[1,2]
        # left BC: insulated
        f_src[1] = ξ*(ρcp_i[1]*dV_l[1])*T_i[1]/dt+θ2*C_mat[1,2]*(T_i[1]-T_i[2])

        C_mat[wi, wi-1] = -θ1*ξ*k_j[wi-1]*r_j[wi-1]/(r_i[wi]-r_i[wi-1])
        C_mat[wi, wi] = ξ*(ρcp_i[wi]*dV_r[wi-1])/dt-C_mat[wi, wi-1]
        # Right BC: Fixed Heat Flux
        f_src[wi] = ξ*(ρcp_i[wi]*dV_r[wi-1])*T_i[wi]/dt+θ2*C_mat[wi,wi-1]*(T_i[wi]-T_i[wi-1])
        f_src[wi] += q_fix*AsR

        T_i = C_mat\f_src
        T_profile[:,j] = T_i
    end
    return T_profile
end


end