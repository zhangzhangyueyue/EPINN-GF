function [gradientsU, gradientsV, gradientsW, loss, loss_pde, lossU, lossStress] = ...
    modelGradients3D(parametersU, parametersV, parametersW, ...
    dlX, dlY, dlZ, dlH, dlUx_true, dlUy_true, dlUz_true, dlStress_xx_true, dlStress_yy_true, dlStress_zz_true, dlStress_xy_true, dlStress_yz_true, dlStress_xz_true, ...
    E, nu)    

    U = model_LBFGS_3NN_U(parametersU, dlX, dlY, dlZ, dlH);
    V = model_LBFGS_3NN_V(parametersV, dlX, dlY, dlZ, dlH);
    W = model_LBFGS_3NN_W(parametersW, dlX, dlY, dlZ, dlH);

    gradientsU = dlgradient(sum(U, 'all'), {dlX, dlY, dlZ}, 'EnableHigherDerivatives', true);
    Ux = gradientsU{1};
    Uy = gradientsU{2};
    Uz = gradientsU{3};
    
    gradientsV = dlgradient(sum(V, 'all'), {dlX, dlY, dlZ}, 'EnableHigherDerivatives', true);
    Vx = gradientsV{1};
    Vy = gradientsV{2};
    Vz = gradientsV{3};
    
    gradientsW = dlgradient(sum(W, 'all'), {dlX, dlY, dlZ}, 'EnableHigherDerivatives', true);
    Wx = gradientsW{1};
    Wy = gradientsW{2};
    Wz = gradientsW{3};

    Uxx = dlgradient(sum(Ux, 'all'), dlX, 'EnableHigherDerivatives', true);
    Uyy = dlgradient(sum(Uy, 'all'), dlY, 'EnableHigherDerivatives', true);
    Uzz = dlgradient(sum(Uz, 'all'), dlZ, 'EnableHigherDerivatives', true);
    
    Vxx = dlgradient(sum(Vx, 'all'), dlX, 'EnableHigherDerivatives', true);
    Vyy = dlgradient(sum(Vy, 'all'), dlY, 'EnableHigherDerivatives', true);
    Vzz = dlgradient(sum(Vz, 'all'), dlZ, 'EnableHigherDerivatives', true);
    
    Wxx = dlgradient(sum(Wx, 'all'), dlX, 'EnableHigherDerivatives', true);
    Wyy = dlgradient(sum(Wy, 'all'), dlY, 'EnableHigherDerivatives', true);
    Wzz = dlgradient(sum(Wz, 'all'), dlZ, 'EnableHigherDerivatives', true);
    
    Uxy = dlgradient(sum(Ux, 'all'), dlY, 'EnableHigherDerivatives', true);
    Uxz = dlgradient(sum(Ux, 'all'), dlZ, 'EnableHigherDerivatives', true);
    Vxy = dlgradient(sum(Vx, 'all'), dlY, 'EnableHigherDerivatives', true);
    Vyz = dlgradient(sum(Vy, 'all'), dlZ, 'EnableHigherDerivatives', true);
    Wxz = dlgradient(sum(Wx, 'all'), dlZ, 'EnableHigherDerivatives', true);
    Wyz = dlgradient(sum(Wy, 'all'), dlZ, 'EnableHigherDerivatives', true);

    lambda = E * nu / ((1 + nu) * (1 - 2 * nu));
    mu = E / (2 * (1 + nu));
    
    % PDE loss
    fx = mu * (Uxx + Uyy + Uzz) + (lambda + mu) * (Uxx + Vxy + Wxz);
    fy = mu * (Vxx + Vyy + Vzz) + (lambda + mu) * (Uxy + Vyy + Wyz);
    fz = mu * (Wxx + Wyy + Wzz) + (lambda + mu) * (Uxz + Vyz + Wzz);
    
    zeroTargetx = zeros(size(fx), 'like', fx);
    zeroTargety = zeros(size(fy), 'like', fy);
    zeroTargetz = zeros(size(fz), 'like', fz);
    loss_pde = mse(fx, zeroTargetx) + mse(fy, zeroTargety) + mse(fz, zeroTargetz);

    epsilon_xx = Ux;
    epsilon_yy = Vy;
    epsilon_zz = Wz;
    gamma_xy = Uy + Vx;
    gamma_yz = Vz + Wy;
    gamma_xz = Uz + Wx;

    sigma_xx = 2 * mu * epsilon_xx + lambda * (epsilon_xx + epsilon_yy + epsilon_zz);
    sigma_yy = 2 * mu * epsilon_yy + lambda * (epsilon_xx + epsilon_yy + epsilon_zz);
    sigma_zz = 2 * mu * epsilon_zz + lambda * (epsilon_xx + epsilon_yy + epsilon_zz);
    tau_xy = mu * gamma_xy;
    tau_yz = mu * gamma_yz;
    tau_xz = mu * gamma_xz;
    
    % Displacement loss
    lossU = mse(U, dlUx_true) + mse(V, dlUy_true) + mse(W, dlUz_true);
    
    % Stress loss
    lossStress = mse(sigma_xx, dlStress_xx_true) + ...
                      mse(sigma_yy, dlStress_yy_true) + ...
                      mse(sigma_zz, dlStress_zz_true) + ...
                      mse(tau_xy, dlStress_xy_true) + ...
                      mse(tau_yz, dlStress_yz_true) + ...
                      mse(tau_xz, dlStress_xz_true);
    
    % Total loss
    loss = lossU + 0.1 * loss_pde;

    gradientsU = dlgradient(loss, parametersU);
    gradientsV = dlgradient(loss, parametersV);
    gradientsW = dlgradient(loss, parametersW);

end