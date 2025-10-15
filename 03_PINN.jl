using NeuralPDE
using ModelingToolkit
using Lux
using Optimization, OptimizationOptimisers, OptimizationOptimJL
using Random
using DomainSets: Interval
using DelimitedFiles   # 추가: CSV 저장용(표준 라이브러리)

# 파라미터 설정
const ρ  = 1458.0
const cp = 830.0
const k  = 1.0
const R_out  = 0.0425
const R_in = 0.004765
const tmax = 5114.0
const T0 =  446.0+273.15
const q  = 5300.0
@parameters r t
# 독립변수와 미지수 선언
@variables T(..)
# 의존 미지수 선언

Dt  = Differential(t)
# 시간에 대한 미분 연산자
Dr  = Differential(r)
# 반경 방향 미분 연산자
Drr = Differential(r)^2
# 반경 방향 2계 미분 연산자

# r를 곱해 특이성(1/r) 제거한 형태: ρcp r T_t = k(r T_rr + T_r)

eq = ρ*cp*r*Dt(T(r,t)) ~ k*(r*Drr(T(r,t)) + Dr(T(r,t)))
# 이퀘이션 객체 생성 ~은 심볼릭 등호 역할

# 경계/초기 조건
bcs = [
    T(r, 0) ~ T0,                 # 초기조건
    Dr(T(R_in, t)) ~ 0.0,         # 내벽 단열
    -k*Dr(T(R_out, t)) ~ q   # 외벽 플럭스(선열량 q[W/m] 사용 시)
    # 표면열유속 q″[W/m²] 를 직접 쓴다면 ↓ 를 쓰세요
    # -k*Dr(T(R_out, t)) ~ q
]

# 정의역
domains = [
    r ∈ Interval(R_in, R_out),
    t ∈ Interval(0.0, tmax)
]

# PDE 시스템
pde_system = PDESystem([eq], bcs, domains, [r, t], [T]; name=:cyl_1d)

# PINN 모델(Lux) - 입력 정규화 레이어 추가
const μr = (R_in + R_out)/2
const σr = (R_out - R_in)/2
const μt = tmax/2
const σt = tmax/2
@assert σr > 0 && σt > 0

# 입력 정규화 함수: [r,t] → [(r-μr)/σr, (t-μt)/σt]
norm_rt(x) = (x .- [μr, μt]) ./ [σr, σt]

nn = Lux.Chain(
    norm_rt,                     # 입력 스케일 정규화
    Lux.Dense(2, 64, tanh),
    Lux.Dense(64, 64, tanh),
    Lux.Dense(64, 64, tanh),
    Lux.Dense(64, 1)
)

# 학습 전략: 격자 샘플링
strategy = NeuralPDE.GridTraining([50,50])

discretization = PhysicsInformedNN(nn, strategy)

# 최적화 문제 생성
prob = NeuralPDE.discretize(pde_system, discretization)

# 학습(ADAM → BFGS 파인튜닝)
res1 = Optimization.solve(prob, Optimisers.Adam(3e-4); maxiters=3000)
prob2 = remake(prob; u0 = res1.u)
res2 = Optimization.solve(prob2, Optim.BFGS(); maxiters=2000)

# 예측 함수
φ = discretization.phi
predict_T(rval, tval) = first(φ([rval, tval], res2.u))

# 특정 반경에서 시간 시계열 샘플링 함수 (파일명 라벨 추가)
function sample_time_series_at_radius(Rpos; n=10_000, label::Union{Nothing,String}=nothing)
    @assert R_in <= Rpos <= R_out "Rpos must be in [R_in, R_out]"
    tgrid = range(0.0, tmax; length=n)
    Tseries = map(t -> predict_T(Rpos, t), tgrid)

    # 라벨 없으면 반경값으로 자동 라벨 생성 ('.' → 'p')
    default_lbl = "R" * replace(string(round(Rpos; digits=6)), "." => "p")
    fname_lbl = isnothing(label) ? default_lbl : label
    csv_path = joinpath(@__DIR__, "T_at_$(fname_lbl).csv")

    # CSV 저장
    open(csv_path, "w") do io
        write(io, "t,T\n")
        writedlm(io, hcat(collect(tgrid), Tseries), ',')
    end
    return tgrid, Tseries, csv_path
end

# 스크립트로 실행 시 동작
if abspath(PROGRAM_FILE) == @__FILE__
    Random.seed!(123)
    t_out, T_out, f_out = sample_time_series_at_radius(R_out - 0.005; n=10_000, label="Rout_m5mm")
    t_in,  T_in,  f_in  = sample_time_series_at_radius(R_in + 0.005; n=10_000, label="Rin_p5mm")
    println("Saved: ", f_out)
    println("Saved: ", f_in)
end
