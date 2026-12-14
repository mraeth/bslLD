# How a species couples to a field solve, chosen by the response class of its model:
#   Magnetised   ⊥ current responds through (q²n/m) E (kinetic, Lorentz fluid)
#   Drift        E×B current; carries the polarisation density (drift-kinetic and drift-fluid electrons)
# Models add their `response_class` method where they are defined.

abstract type ResponseClass end
struct Magnetised <: ResponseClass end
struct Drift <: ResponseClass end
response_class(::Kinetic) = Magnetised()
response_class(sp::Species) = response_class(getfield(sp, :model))
is_drift(sp::Species) = response_class(sp) isa Drift
