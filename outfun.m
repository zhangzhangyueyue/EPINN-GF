function stop = outfun(x, optimValues, state)
    global TestErrU TestErrV TestErrW
    global TestErrHistory
    
    stop = false; 
    switch state
        case 'init'
            disp('Starting optimization');
            TestErrHistory.TestErrU = [];
            TestErrHistory.TestErrV = [];
            TestErrHistory.TestErrW = [];
            
        case 'iter'
            if ~isempty(TestErrU)
                TestErrHistory.TestErrU(end+1) = TestErrU(end);
                TestErrHistory.TestErrV(end+1) = TestErrV(end);
                TestErrHistory.TestErrW(end+1) = TestErrW(end);
            end
            
            fprintf('Iteration %d, fval = %.4e\n', optimValues.iteration, optimValues.fval);
            
        case 'done'
            disp('Finished optimization');
    end
end