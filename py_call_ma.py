import matlab.engine
import numpy as np
eng = matlab.engine.start_matlab()
try:
    data1 = np.loadtxt(r'LB_spectrum_IC.csv', delimiter=',')
    data2 = np.loadtxt(r'LB_spectrum_OC.csv', delimiter=',')
    data1_process = data1[:, :16]
    data2_process = data2[:, :16]
    mean_data1 = np.mean(data1_process, axis=0)
    std_data1 = np.std(data1_process, axis=0, ddof=0)
    data1_normalized = np.abs((data1_process - mean_data1) / std_data1)
    data2_normalized = np.abs((data2_process - mean_data1) / std_data1)
    valid_runlengths = []
    total_attempts = 0
    while len(valid_runlengths) < 500:
        total_attempts += 1
        sample1 = data1_normalized[np.random.choice(data1_normalized.shape[0], size=100, replace=True)]
        sample2 = data2_normalized[np.random.choice(data2_normalized.shape[0], size=2000, replace=False)]
        combined_data = np.vstack((sample1, sample2))
        matlab_Data = matlab.double(combined_data.tolist())
        runlength, climit = eng.RobustDFEWMA(1.0, 10.0, 15.0, 2000.0, 500.0, 100.0, 0.0, 0.005, 1000.0, 0.01, matlab_Data, nargout=2)
        if runlength > 100:
            valid_runlengths.append(runlength)
    ARL = np.mean(valid_runlengths)
    SDRL = np.std(valid_runlengths)
    SE = SDRL / np.sqrt(500)
finally:
    eng.quit()
