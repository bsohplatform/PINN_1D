module Solid_Properties

export density_calc, heat_capacity_calc, thermal_conductivity_calc

density_calc(::Val{:Concrete}, T) = 2300.0


heat_capacity_calc(::Val{:Concrete}, T) = 880.0


thermal_conductivity_calc(::Val{:Concrete}, T) = 1.7

end