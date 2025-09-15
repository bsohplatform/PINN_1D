using Flux, Optimisers, Zygote, Random

# 물성 상수
const ρ = 2300.0
const cp = 880.0
const k  = 1.7

# 스칼라 예측 및 도함수 (Zygote 사용)
T(nn, r, t) = first(nn([r, t]))
dT_dr(nn, r, t)   = Zygote.gradient(rr -> T(nn, rr, t), r)[1]
dT_dt(nn, r, t)   = Zygote.gradient(tt -> T(nn, r, tt), t)[1]
d2T_dr2(nn, r, t) = Zygote.gradient(rr -> dT_dr(nn, rr, t), r)[1]

# 축대칭 라플라시안(원점 특이성 회피)
lap_axisymmetric(nn, r, t; rth=5e-4) =
    (r <= rth) ? d2T_dr2(nn, r, t) : (d2T_dr2(nn, r, t) + dT_dr(nn, r, t)/r)

# 샘플링
function sample_pde(N, R, tmax, epsr)
    xs, ys = rand(N), rand(N)
    rs = @. epsr + (R - epsr)*(xs^2)        # r~0에 더 촘촘
    ts = @. 1e-6 + (tmax - 1e-6)*(ys^2)     # t>0
    return collect(zip(rs, ts))
end
sample_center(N, tmax; epsr=1e-6) = [(epsr, rand()*tmax) for _ in 1:N]  # dT/dr=0
sample_outer(N, R, tmax)         = [(R,    rand()*tmax) for _ in 1:N]   # -k dT/dr = q
sample_ic(N, R)                  = [(rand()*R, 0.0)     for _ in 1:N]   # T(r,0)=T0

# 손실들
function physics_loss(nn, pts)
    s = 0.0
    @inbounds for (r,t) in pts
        Tt  = dT_dt(nn, r, t)
        lap = lap_axisymmetric(nn, r, t)
        res = ρ*cp*Tt - k*lap
        s  += res^2
    end
    return s/length(pts)
end

function center_loss(nn, pts)  # 축대칭: dT/dr = 0
    s = 0.0
    @inbounds for (r,t) in pts
        s += dT_dr(nn, r, t)^2
    end
    return s/length(pts)
end

function outer_flux_loss(nn, pts, q)  # -k dT/dr = q
    s = 0.0
    @inbounds for (r,t) in pts
        res = -k*dT_dr(nn, r, t) - q
        s += res^2
    end
    return s/length(pts)
end

function ic_loss(nn, pts, T0)
    s = 0.0
    @inbounds for (r,t) in pts
        s += (T(nn, r, t) - T0)^2
    end
    return s/length(pts)
end

# 메인
function run_full_PINN(;EPOCHS=2000, LR=3e-4, WIDTH=64, DEPTH=4,
                        R=0.05, T0=300.0, q=2.0e4, tmax=100.0, EPSR=1e-6,
                        Npde=4096, Nbc=512, Nic=1024,
                        w_pde=1.0, w_center=1.0, w_outer=1.0, w_ic=1.0)

    Random.seed!(123)

    mknet(;width=WIDTH,depth=DEPTH) = Chain(
        Dense(2, width, tanh),
        [Dense(width, width, tanh) for _ in 1:(depth-1)]...,
        Dense(width, 1)
    )
    nn = mknet()

    # 샘플 포인트
    pde_pts = sample_pde(Npde, R, tmax, EPSR)
    cen_pts = sample_center(Nbc, tmax; epsr=EPSR)
    out_pts = sample_outer(Nbc, R, tmax)
    ic_pts  = sample_ic(Nic, R)

    total_loss(nn) = w_pde*physics_loss(nn, pde_pts) +
                     w_center*center_loss(nn, cen_pts) +
                     w_outer*outer_flux_loss(nn, out_pts, q) +
                     w_ic*ic_loss(nn, ic_pts, T0)

    ps, st = Flux.setup(Optimisers.Adam(LR), nn)

    for it in 1:EPOCHS
        l, back = Flux.withgradient(ps) do
            total_loss(nn)
        end
        Flux.update!(st, ps, back)

        if it % 200 == 0
            @info "iter=$it loss=$(round(l, sigdigits=5))"
        end
    end

    return nn
end

# 실행
nn = run_full_PINN()
