module Solid_Properties

export density_calc, heat_capacity_calc, thermal_conductivity_calc
export set_prop_params!, get_prop_params, register_material!, materials

"재료별 물성 파라미터(단위: ρ0[kg/m^3], αρ[kg/m^3/K], Tref[K], a,b,c[J/kg/K], k0,k1,k2[W/m/K])"
struct PropParams
    ρ0::Float64     # 기준 밀도
    αρ::Float64     # 밀도 온도의존 계수(선형)
    Tref::Float64   # 기준 온도
    a_cp::Float64   # cp(T) = a + b T + c T^2
    b_cp::Float64
    c_cp::Float64
    k0::Float64     # k(T) = k0 + k1 T + k2 / T
    k1::Float64
    k2::Float64
end

"재료 DB: 필요 재료를 여기에 추가"
const _DB = Dict{Symbol, PropParams}(
    :Concrete => PropParams(1458.0, 0.0, 293.15, 830.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    :Steel    => PropParams(7850.0, 0.0, 293.15, 500.0, 0.0, 0.0, 45.0, 0.0, 0.0),
)

"등록된 재료 목록"
materials() = collect(keys(_DB))

"파라미터 조회"
get_prop_params(mat::Symbol) = _DB[mat]

"파라미터 갱신(존재 재료). 미지정 인자는 기존 값 유지"
function set_prop_params!(mat::Symbol; ρ0::Float64=_DB[mat].ρ0,
                                       αρ::Float64=_DB[mat].αρ,
                                       Tref::Float64=_DB[mat].Tref,
                                       a_cp::Float64=_DB[mat].a_cp,
                                       b_cp::Float64=_DB[mat].b_cp,
                                       c_cp::Float64=_DB[mat].c_cp,
                                       k0::Float64=_DB[mat].k0,
                                       k1::Float64=_DB[mat].k1,
                                       k2::Float64=_DB[mat].k2)
    _DB[mat] = PropParams(ρ0, αρ, Tref, a_cp, b_cp, c_cp, k0, k1, k2)
    return _DB[mat]
end

"새 재료 등록"
function register_material!(mat::Symbol; ρ0::Float64, αρ::Float64=0.0, Tref::Float64=293.15,
                                        a_cp::Float64, b_cp::Float64=0.0, c_cp::Float64=0.0,
                                        k0::Float64, k1::Float64=0.0, k2::Float64=0.0)
    _DB[mat] = PropParams(ρ0, αρ, Tref, a_cp, b_cp, c_cp, k0, k1, k2)
    return _DB[mat]
end

# ========== 물성 함수들(온도의존) ==========
"밀도 ρ(T) = ρ0 + αρ (T - Tref)"
density_calc(::Val{M}, T) where {M} = (_DB[M].ρ0 + _DB[M].αρ*(T - _DB[M].Tref))

"비열 cp(T) = a + b T + c T^2"
heat_capacity_calc(::Val{M}, T) where {M} = (_DB[M].a_cp + _DB[M].b_cp*T + _DB[M].c_cp*T*T)

"열전도도 k(T) = k0 + k1 T + k2 / T"
thermal_conductivity_calc(::Val{M}, T) where {M} = (_DB[M].k0 + _DB[M].k1*T + _DB[M].k2/ T)

end