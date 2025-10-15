include("01_Cylinder_Conduction_1D.jl")

using .Cylinder_Conduction_1D
using Plots
using DataFrames
using CSV

N_t = 10000
N_r = 21


num, state = Cylinder_FVM(0.004765, 0.0425, 5114, 446.0+273.15, N_r, N_t)
T_profile = Cylinder_FVM(num, state; q_in = 0, q_out = 5300, θ1=0.5)
T_profile_C = T_profile .- 273.15

x = range(0.004765, 0.0425, length=N_r)      # 위치
t = range(0, 5114, length=N_t)     # 시간  


# 애니메이션 생성
anim = @animate for j in 1:50:N_t
    plot(x, T_profile_C[:, j],
        ylim = (minimum(T_profile_C)*0.9, maximum(T_profile_C)*1.1),
        title = "Time = $(round(t[j], digits=2)) s",
        xlabel = "Position",
        ylabel = "Temperature",
        legend = false
    )
end
# GIF 저장
gif(anim, "temperature_evolution.gif", fps = 10)

# 엑셀/CSV 저장용 테이블(행: 시간, 열: r 인덱스)
colnames = [:t; [Symbol("r_$i") for i in 1:N_r]]
df_out = DataFrame(hcat(collect(t), permutedims(T_profile_C)), colnames)

# CSV 저장
CSV.write("T_profile_C.csv", df_out)