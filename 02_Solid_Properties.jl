module Solid_Properties

export density_calc, heat_capacity_calc, thermal_conductivity_calc

density_calc(::Val{:Concrete}, T) = 1458


heat_capacity_calc(::Val{:Concrete}, T) = 830


thermal_conductivity_calc(::Val{:Concrete}, T) = 1.0

end