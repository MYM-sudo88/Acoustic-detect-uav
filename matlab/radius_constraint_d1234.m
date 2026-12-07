function [c, ceq] = radius_constraint_d1234(x, Rmax)
% constraint: d1 + d2 + d3 + d4 <= Rmax

    c = sum(x) - Rmax;
    ceq = [];
end