function [loss,gradientsUVW] = objFunc3D(parametersUVW, ...
        dlX, dlY, dlZ, dlH, dlUx_true, dlUy_true, dlUz_true, dlStress_xx_true, dlStress_yy_true, dlStress_zz_true, dlStress_xy_true, dlStress_yz_true, dlStress_xz_true, ...
        dlX_test, dlY_test, dlZ_test, dlH_test, dlUx_true_test, dlUy_true_test, dlUz_true_test, dlStress_xx_true_test, dlStress_yy_true_test, dlStress_zz_true_test, dlStress_xy_true_test, dlStress_yz_true_test, dlStress_xz_true_test, ...
        parameterNamesU, parameterSizesU, parameterNamesV, parameterSizesV, parameterNamesW, parameterSizesW, E, nu)

    global TestErrU TestErrV TestErrW
    global LossHistory TestErrHistory

    % Initialization
    if isempty(LossHistory)
    LossHistory    = struct('loss',[],'loss_pde',[],'lossU',[]);
    TestErrHistory = struct('TestErrU',[],'TestErrV',[],'TestErrW',[]);
    end
    
    parametersUVW = dlarray(parametersUVW);
    N = floor(numel(parametersUVW)/3);
    parametersUvec = parametersUVW(1:N);
    parametersVvec = parametersUVW(N+1:2*N);
    parametersWvec = parametersUVW(2*N+1:floor(numel(parametersUVW)));
    
    parametersU = parameterVectorToStruct(parametersUvec, parameterNamesU, parameterSizesU);
    parametersV = parameterVectorToStruct(parametersVvec, parameterNamesV, parameterSizesV);
    parametersW = parameterVectorToStruct(parametersWvec, parameterNamesW, parameterSizesW);
    
    [gradientsU, gradientsV, gradientsW, loss, loss_pde, lossU, lossStress] = dlfeval(@modelGradients3D,...
        parametersU, parametersV, parametersW, ...
        dlX, dlY, dlZ, dlH, dlUx_true, dlUy_true, dlUz_true, dlStress_xx_true, dlStress_yy_true, dlStress_zz_true, dlStress_xy_true, dlStress_yz_true, dlStress_xz_true, ...
        E, nu); 

    gradientsUvec = parameterStructToVector(gradientsU);
    gradientsUvec = double(extractdata(gradientsUvec));
    gradientsVvec = parameterStructToVector(gradientsV);
    gradientsVvec = double(extractdata(gradientsVvec));
    gradientsWvec = parameterStructToVector(gradientsW);
    gradientsWvec = double(extractdata(gradientsWvec));
    gradientsUVW = [gradientsUvec; gradientsVvec; gradientsWvec];
    
    loss = double(extractdata(loss));
    
    dlUPred = model_LBFGS_3NN_U(parametersU, dlX_test, dlY_test, dlZ_test, dlH_test);
    dlVPred = model_LBFGS_3NN_V(parametersV, dlX_test, dlY_test, dlZ_test, dlH_test);
    dlWPred = model_LBFGS_3NN_W(parametersW, dlX_test, dlY_test, dlZ_test, dlH_test);
    
    errU = norm(extractdata(dlUPred) - extractdata(dlUx_true_test)) / norm(extractdata(dlUx_true_test));
    errV = norm(extractdata(dlVPred) - extractdata(dlUy_true_test)) / norm(extractdata(dlUy_true_test));
    errW = norm(extractdata(dlWPred) - extractdata(dlUz_true_test)) / norm(extractdata(dlUz_true_test));
    
    TestErrU = [TestErrU; errU];
    TestErrV = [TestErrV; errV];
    TestErrW = [TestErrW; errW];

    LossHistory.loss(end+1)      = loss;
    LossHistory.loss_pde(end+1)  = double(extractdata(loss_pde));
    LossHistory.lossU(end+1)= double(extractdata(lossU));

    TestErrHistory.TestErrU(end+1) = TestErrU(end);
    TestErrHistory.TestErrV(end+1) = TestErrV(end);
    TestErrHistory.TestErrW(end+1) = TestErrW(end);

end