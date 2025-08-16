function [sx, sy, sz, sxy, sxz, syz] = computeStressComponents(U, V, W, X, Y, Z, E, nu)

    gradsU = dlgradient(sum(U,'all'), {X, Y, Z}, 'RetainData', true, 'EnableHigherDerivatives', true);
    Ux = gradsU{1}; Uy = gradsU{2}; Uz = gradsU{3};

    gradsV = dlgradient(sum(V,'all'), {X, Y, Z}, 'RetainData', true, 'EnableHigherDerivatives', true);
    Vx = gradsV{1}; Vy = gradsV{2}; Vz = gradsV{3};

    gradsW = dlgradient(sum(W,'all'), {X, Y, Z}, 'RetainData', true, 'EnableHigherDerivatives', true);
    Wx = gradsW{1}; Wy = gradsW{2}; Wz = gradsW{3};

    mu     = E/(2*(1+nu));
    lambda = E*nu/((1+nu)*(1-2*nu));
    eps_xx = Ux;
    eps_yy = Vy;  
    eps_zz = Wz;
    eps_xy = Uy + Vx;
    eps_xz = Uz + Wx;
    eps_yz = Vz + Wy;

    sx  = lambda * (eps_xx + eps_yy + eps_zz) + 2 * mu * eps_xx;
    sy  = lambda * (eps_xx + eps_yy + eps_zz) + 2 * mu * eps_yy;
    sz  = lambda * (eps_xx + eps_yy + eps_zz) + 2 * mu * eps_zz;
    sxy = mu * eps_xy;
    sxz = mu * eps_xz;
    syz = mu * eps_yz;
end