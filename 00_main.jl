include("01_Cylinder_Conduction_1D.jl")

using .Cylinder_Conduction_1D
using Plots

N_t = 1000
N_r = 20

num, state = Cylinder_FVM(0.0, 0.05, 100, 300.0, N_r, N_t)
T_profile = Cylinder_FVM(num, state; q_fix = 20000.0, θ1=0.5)


x = range(0, 0.05, length=N_r)      # 위치
t = range(0, 100, length=N_t)     # 시간  
# 애니메이션 생성
anim = @animate for j in 1:2:N_t
    plot(x, T_profile[:, j],
        ylim = (minimum(T_profile)*0.9, maximum(T_profile)*1.1),
        title = "Time = $(round(t[j], digits=2)) s",
        xlabel = "Position",
        ylabel = "Temperature",
        legend = false
    )
end

# GIF 저장
gif(anim, "temperature_evolution.gif", fps = 10)