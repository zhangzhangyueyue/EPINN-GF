%% Main function
clear all; 
close all; 
clc
rng('default')

%% Physical Parameters
E = 12;        % Lumbar Vertebrae：Young's modulus (GPa)
nu = 0.3;       % Lumbar Vertebrae：Poisson's ratio
% E = 0.45;        % Intervertebral Disc：Young's modulus (GPa)
% nu = 0.3;       % Intervertebral Disc：Poisson's ratio
% E = 0.05;        % Cartilage：Young's modulus (GPa)
% nu = 0.3;       % Cartilage：Poisson's ratio

%% Training Data
data = readmatrix('C:\EPINN_GF\Train_Data.xlsx');
X = data(:,2);
Y = data(:,3);
Z = data(:,4);
H = data(:,5:14);
Ux_true = data(:,15);
Uy_true = data(:,16);
Uz_true = data(:,17);
Stress_xx_true = data(:,18);
Stress_yy_true = data(:,19);
Stress_zz_true = data(:,20);
Stress_xy_true = data(:,21);
Stress_yz_true = data(:,22);
Stress_xz_true = data(:,23);

%% Test Data
data_test = readmatrix('C:\EPINN_GF\Test_Data.xlsx');
X_test = data_test(:,2);
Y_test = data_test(:,3);
Z_test = data_test(:,4);
H_test = data_test(:,5:14);
Ux_true_test = data_test(:,15);
Uy_true_test = data_test(:,16);
Uz_true_test = data_test(:,17);
Stress_xx_true_test = data_test(:,18);
Stress_yy_true_test = data_test(:,19);
Stress_zz_true_test = data_test(:,20);
Stress_xy_true_test = data_test(:,21);
Stress_yz_true_test = data_test(:,22);
Stress_xz_true_test = data_test(:,23);

%% Convert to dlarray
dlX = dlarray(X', 'CB');
dlY = dlarray(Y', 'CB');
dlZ = dlarray(Z', 'CB');
dlH = dlarray(H', 'CB');
dlUx_true = dlarray(Ux_true', 'CB');
dlUy_true = dlarray(Uy_true', 'CB');
dlUz_true = dlarray(Uz_true', 'CB');
dlStress_xx_true = dlarray(Stress_xx_true', 'CB');
dlStress_yy_true = dlarray(Stress_yy_true', 'CB');
dlStress_zz_true = dlarray(Stress_zz_true', 'CB');
dlStress_xy_true = dlarray(Stress_xy_true', 'CB');
dlStress_yz_true = dlarray(Stress_yz_true', 'CB');
dlStress_xz_true = dlarray(Stress_xz_true', 'CB');

dlX_test = dlarray(X_test', 'CB');
dlY_test = dlarray(Y_test', 'CB');
dlZ_test = dlarray(Z_test', 'CB');
dlH_test = dlarray(H_test', 'CB');
dlUx_true_test = dlarray(Ux_true_test', 'CB');
dlUy_true_test = dlarray(Uy_true_test', 'CB');
dlUz_true_test = dlarray(Uz_true_test', 'CB');
dlStress_xx_true_test = dlarray(Stress_xx_true_test', 'CB');
dlStress_yy_true_test = dlarray(Stress_yy_true_test', 'CB');
dlStress_zz_true_test = dlarray(Stress_zz_true_test', 'CB');
dlStress_xy_true_test = dlarray(Stress_xy_true_test', 'CB');
dlStress_yz_true_test = dlarray(Stress_yz_true_test', 'CB');
dlStress_xz_true_test = dlarray(Stress_xz_true_test', 'CB');

%% Training Setup
MaxFuncEval = 50;
% Optimize using the fmincon optmizer with the LBFGS algorithm
options = optimoptions('fmincon',...
    'HessianApproximation','lbfgs',...
    'MaxIterations',2*MaxFuncEval,...
    'MaxFunctionEvaluations',MaxFuncEval,...
    'OutputFcn',@outfun,...
    'OptimalityTolerance',1e-8,...
    'SpecifyObjectiveGradient',true);
options.Display = 'iter';

%% Main training
numTest = 1;
TestErr_LBFGS_U = struct();
TestErr_LBFGS_V = struct();
TestErr_LBFGS_W = struct();

global LossHistory TestErrHistory
LossHistory = struct('loss', [], 'loss_pde', [], 'lossU', []);
TestErrHistory = struct('TestErrU', [], 'TestErrV', [], 'TestErrW', []);

for i = 1:numTest
    fprintf('\n=== Executing independent training run %d of %d ===\n', i, numTest);

    %% Initialize three neural networks
    numLayers = 4;
    numNeurons = 40;
    
    % Initialize the U-network
    parametersU = struct();
    sz = [numNeurons 13];
    % First layer
    parametersU.fc1_Weights = initializeGlorot(sz, numNeurons, 13);
    parametersU.fc1_Bias = initializeZeros([numNeurons 1], 'double');
    % Hidden layers
    for layerNumber=2:numLayers-1
        name = "fc"+layerNumber;
        sz = [numNeurons numNeurons];
        numIn = numNeurons;
        parametersU.(name + "_Weights") = initializeGlorot(sz,numNeurons,numIn);
        parametersU.(name + "_Bias") = initializeZeros([numNeurons 1],'double');
    end
    % Output layer
    sz = [1 numNeurons];
    numIn = numNeurons;
    parametersU.("fc" + numLayers + "_Weights") = initializeGlorot(sz,1,numIn);
    parametersU.("fc" + numLayers + "_Bias") = initializeZeros([1 1],'double');
    
    % Initialize the V-network
    parametersV = struct();
    sz = [numNeurons 13];
    % First layer
    parametersV.fc1_Weights = initializeGlorot(sz, numNeurons, 13);
    parametersV.fc1_Bias = initializeZeros([numNeurons 1], 'double');
    % Hidden layers
    for layerNumber=2:numLayers-1
        name = "fc"+layerNumber;
        sz = [numNeurons numNeurons];
        numIn = numNeurons;
        parametersV.(name + "_Weights") = initializeGlorot(sz,numNeurons,numIn);
        parametersV.(name + "_Bias") = initializeZeros([numNeurons 1],'double');
    end
    % Output layer
    sz = [1 numNeurons];
    numIn = numNeurons;
    parametersV.("fc" + numLayers + "_Weights") = initializeGlorot(sz,1,numIn);
    parametersV.("fc" + numLayers + "_Bias") = initializeZeros([1 1],'double');
    
    % Initialize the W-network
    parametersW = struct();
    sz = [numNeurons 13];
    % First layer
    parametersW.fc1_Weights = initializeGlorot(sz, numNeurons, 13);
    parametersW.fc1_Bias = initializeZeros([numNeurons 1], 'double');
    % Hidden layers
    for layerNumber=2:numLayers-1
        name = "fc"+layerNumber;
        sz = [numNeurons numNeurons];
        numIn = numNeurons;
        parametersW.(name + "_Weights") = initializeGlorot(sz,numNeurons,numIn);
        parametersW.(name + "_Bias") = initializeZeros([numNeurons 1],'double');
    end
    % Output layer
    sz = [1 numNeurons];
    numIn = numNeurons;
    parametersW.("fc" + numLayers + "_Weights") = initializeGlorot(sz,1,numIn);
    parametersW.("fc" + numLayers + "_Bias") = initializeZeros([1 1],'double');
    
    %% Train the network
    global TestErrU TestErrV TestErrW
    
    % Parameter transformation 
    [parametersUvec, parameterNamesU, parameterSizesU] = parameterStructToVector(parametersU);
    [parametersVvec, parameterNamesV, parameterSizesV] = parameterStructToVector(parametersV); 
    [parametersWvec, parameterNamesW, parameterSizesW] = parameterStructToVector(parametersW);
    parametersUvec = extractdata(parametersUvec);
    parametersVvec = extractdata(parametersVvec);
    parametersWvec = extractdata(parametersWvec);
    parametersUVW = double([parametersUvec; parametersVvec; parametersWvec]);

    % Train the network
    tstart = tic;
    objFun = @(parameters) objFunc3D(parameters, ...
        dlX, dlY, dlZ, dlH, dlUx_true, dlUy_true, dlUz_true, dlStress_xx_true, dlStress_yy_true, dlStress_zz_true, dlStress_xy_true, dlStress_yz_true, dlStress_xz_true, ...
        dlX_test, dlY_test, dlZ_test, dlH_test, dlUx_true_test, dlUy_true_test, dlUz_true_test, dlStress_xx_true_test, dlStress_yy_true_test, dlStress_zz_true_test, dlStress_xy_true_test, dlStress_yz_true_test, dlStress_xz_true_test, ...
        parameterNamesU, parameterSizesU, parameterNamesV, parameterSizesV, parameterNamesW, parameterSizesW, E, nu);
    
    parametersUVW = fmincon(objFun, parametersUVW, [],[],[],[],[],[],[],options);
    toc(tstart)
    
    %% Unpack parameters
    N = floor(numel(parametersUVW)/3);

    parametersUvec = parametersUVW(1:N);
    parametersVvec = parametersUVW(N+1:2*N);
    parametersWvec = parametersUVW(2*N+1:floor(numel(parametersUVW)));
    
    parametersU = parameterVectorToStruct(parametersUvec, parameterNamesU, parameterSizesU);
    parametersV = parameterVectorToStruct(parametersVvec, parameterNamesV, parameterSizesV);
    parametersW = parameterVectorToStruct(parametersWvec, parameterNamesW, parameterSizesW);
    
    %% Validate Data
    data_Val = readmatrix('C:\EPINN_GF\Validate_Data.xlsx');
    X_Val = data_Val(:,2);
    Y_Val = data_Val(:,3);
    Z_Val = data_Val(:,4);
    H_Val = data_Val(:,5:14);
    Ux_true_Val = data_Val(:,15);
    Uy_true_Val = data_Val(:,16);
    Uz_true_Val = data_Val(:,17);
    Stress_xx_true_Val = data_Val(:,18);
    Stress_yy_true_Val = data_Val(:,19);
    Stress_zz_true_Val = data_Val(:,20);
    Stress_xy_true_Val = data_Val(:,21);
    Stress_yz_true_Val = data_Val(:,22);
    Stress_xz_true_Val = data_Val(:,23);
   
    dlX_Val = dlarray(X_Val', 'CB');
    dlY_Val = dlarray(Y_Val', 'CB');
    dlZ_Val = dlarray(Z_Val', 'CB');
    dlH_Val = dlarray(H_Val', 'CB');
    dlUx_true_Val = dlarray(Ux_true_Val', 'CB');
    dlUy_true_Val = dlarray(Uy_true_Val', 'CB');
    dlUz_true_Val = dlarray(Uz_true_Val', 'CB');
    dlStress_xx_true_Val = dlarray(Stress_xx_true_Val', 'CB');
    dlStress_yy_true_Val = dlarray(Stress_yy_true_Val', 'CB');
    dlStress_zz_true_Val = dlarray(Stress_zz_true_Val', 'CB');
    dlStress_xy_true_Val = dlarray(Stress_xy_true_Val', 'CB');
    dlStress_yz_true_Val = dlarray(Stress_yz_true_Val', 'CB');
    dlStress_xz_true_Val = dlarray(Stress_xz_true_Val', 'CB');
    
    dlUPred = model_LBFGS_3NN_U(parametersU, dlX_Val, dlY_Val, dlZ_Val, dlH_Val);
    dlVPred = model_LBFGS_3NN_V(parametersV, dlX_Val, dlY_Val, dlZ_Val, dlH_Val);
    dlWPred = model_LBFGS_3NN_W(parametersW, dlX_Val, dlY_Val, dlZ_Val, dlH_Val);

    UPredDat = extractdata(dlUPred);
    VPredDat = extractdata(dlVPred);
    WPredDat = extractdata(dlWPred);

    %% === Compute stresses on the validation set ===
    fprintf('Computing stress ...\n');
    
    % Create a function handle for stress computation
    stressFcn = @(U,V,W,X,Y,Z) computeStressComponents(U, V, W, X, Y, Z, E, nu);
    
    % Evaluate the stress-computation function using dlfeval
    [stress_xx_pred, stress_yy_pred, stress_zz_pred, stress_xy_pred, stress_xz_pred, stress_yz_pred] = dlfeval(@computeStressComponents, dlUPred, dlVPred, dlWPred, dlX_Val, dlY_Val, dlZ_Val, E, nu);
    
    % Extract data and enforce column-vector format
    stress_xx_pred = extractdata(stress_xx_pred); stress_xx_pred = stress_xx_pred(:);
    stress_yy_pred = extractdata(stress_yy_pred); stress_yy_pred = stress_yy_pred(:);
    stress_zz_pred = extractdata(stress_zz_pred); stress_zz_pred = stress_zz_pred(:);
    stress_xy_pred = extractdata(stress_xy_pred); stress_xy_pred = stress_xy_pred(:);
    stress_xz_pred = extractdata(stress_xz_pred); stress_xz_pred = stress_xz_pred(:);
    stress_yz_pred = extractdata(stress_yz_pred); stress_yz_pred = stress_yz_pred(:);
    
    % Compute stress error
    stress_err_xx = stress_xx_pred - Stress_xx_true_Val;
    stress_err_yy = stress_yy_pred - Stress_yy_true_Val;
    stress_err_zz = stress_zz_pred - Stress_zz_true_Val;
    stress_err_xy = stress_xy_pred - Stress_xy_true_Val;
    stress_err_xz = stress_xz_pred - Stress_xz_true_Val;
    stress_err_yz = stress_yz_pred - Stress_yz_true_Val;

    Ux_true_Val = extractdata(dlUx_true_Val);
    Uy_true_Val = extractdata(dlUy_true_Val);
    Uz_true_Val = extractdata(dlUz_true_Val);

    % Compute error at validation points
    ValErrUx = UPredDat-Ux_true_Val;
    ValErrUy = VPredDat-Uy_true_Val;
    ValErrUz = WPredDat-Uz_true_Val;
    
    % Compute total displacement magnitude
    DisPred = sqrt(UPredDat.^2 + VPredDat.^2 + WPredDat.^2);

    %% === Visualize displacement ===
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, UPredDat, 'filled')
    colorbar
    colormap(jet)
    title('X-Displacement: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_X.fig')
    
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, VPredDat, 'filled')
    colorbar
    colormap(jet)
    title('Y-Displacement: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_Y.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, WPredDat, 'filled')
    colorbar
    colormap(jet)
    title('Z-Displacement: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_Z.fig')
    
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Ux_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('X-Displacement: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_X.fig')
    
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Uy_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('Y-Displacement: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_Y.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Uz_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('Z-Displacement: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_Z.fig')

    %% === Visualize stress ===
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, stress_xx_pred, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{xx} Prediction: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_Stress_xx.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, stress_yy_pred, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{yy} Prediction: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_Stress_yy.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, stress_zz_pred, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{zz} Prediction: EPINN-GF')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\EPINN-GF_Stress_zz.fig')
    
    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Stress_xx_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{xx} True: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_Stress_xx.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Stress_yy_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{yy} True: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_Stress_yy.fig')

    figure()
    scatter3(X_Val, Y_Val, Z_Val, 15, Stress_zz_true_Val, 'filled')
    colorbar
    colormap(jet)
    title('Stress_{zz} True: FEA')
    xlabel('X')
    ylabel('Y')
    zlabel('Z')
    saveas(gcf, 'C:\EPINN_GF\FEA_Stress_zz.fig')
    
    %% === Save results ===
    save('C:\EPINN_GF\EPINN-GF_val_predictions.mat', ...
        'UPredDat', 'VPredDat', 'WPredDat', 'Ux_true_Val', 'Uy_true_Val', 'Uz_true_Val', ...
        'stress_xx_pred', 'stress_yy_pred', 'stress_zz_pred', 'Stress_xx_true_Val', 'Stress_yy_true_Val', 'Stress_zz_true_Val');

end

for ii = 1:numTest
    fname = "time" + ii;
    if ~isfield(TestErr_LBFGS_U, fname)
        TestErr_LBFGS_U.(fname) = NaN;
    end
    if ~isfield(TestErr_LBFGS_V, fname)
        TestErr_LBFGS_V.(fname) = NaN;
    end
    if ~isfield(TestErr_LBFGS_W, fname)
        TestErr_LBFGS_W.(fname) = NaN;
    end
end

%% Statistical results
TestErr_Final_U = [];
TestErr_Final_V = [];
TestErr_Final_W = [];

for i = 1:numTest
    TestErr_Final_U = [TestErr_Final_U TestErr_LBFGS_U.("time" + i)(end)];
    TestErr_Final_V = [TestErr_Final_V TestErr_LBFGS_V.("time" + i)(end)];
    TestErr_Final_W = [TestErr_Final_W TestErr_LBFGS_W.("time" + i)(end)];
end

meanErr_U = mean(TestErr_Final_U, 'omitnan');
stdErr_U  = std(TestErr_Final_U, 'omitnan');

meanErr_V = mean(TestErr_Final_V, 'omitnan');
stdErr_V  = std(TestErr_Final_V, 'omitnan');

meanErr_W = mean(TestErr_Final_W, 'omitnan');
stdErr_W  = std(TestErr_Final_W, 'omitnan');

%% 导出测试集预测 & 真值
dlUPred_test = model_LBFGS_3NN_U(parametersU, dlX_test, dlY_test, dlZ_test, dlH_test);
dlVPred_test = model_LBFGS_3NN_V(parametersV, dlX_test, dlY_test, dlZ_test, dlH_test);
dlWPred_test = model_LBFGS_3NN_W(parametersW, dlX_test, dlY_test, dlZ_test, dlH_test);
UPred_test = extractdata(dlUPred_test);
VPred_test = extractdata(dlVPred_test);
WPred_test = extractdata(dlWPred_test);
save('C:\EPINN_GF\EPINN-GF_test_predictions.mat', ...
     'X_test','Y_test','Z_test', 'UPred_test','VPred_test','WPred_test', 'Ux_true_test','Uy_true_test','Uz_true_test');