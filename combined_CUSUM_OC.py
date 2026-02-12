import numpy as np
def combined_CUSUM(h, k, tau, num_rl, num_eigenvalues, arl0_path, arl1_path, num_pick):
    valid_rl_count = 0
    sum_rl = 0
    rl_list = []
    arl0_data = np.loadtxt(arl0_path, delimiter=',')
    means = np.mean(arl0_data, axis=0)
    stds = np.std(arl0_data, axis=0)
    arl1_data = np.loadtxt(arl1_path, delimiter=',')
    for j in range(num_rl):
        np.random.seed(j)
        indices_arl0 = np.random.choice(arl0_data.shape[0], tau, replace=True)
        data_arl0 = arl0_data[indices_arl0]
        remaining_rows = num_pick - tau
        indices_arl1 = np.random.choice(arl1_data.shape[0], remaining_rows, replace=True)
        data_arl1 = arl1_data[indices_arl1]
        data = np.vstack((data_arl0, data_arl1))
        for col in range(num_eigenvalues):
            data[:, col] = (data[:, col] - means[col]) / stds[col]
        dj = np.ones(num_eigenvalues + 1) / (num_eigenvalues + 1)
        S1_f = np.zeros(num_eigenvalues + 1)
        S2_f = np.zeros(num_eigenvalues + 1)
        S1_l = np.zeros(num_eigenvalues + 1)
        S2_l = np.zeros(num_eigenvalues + 1)
        for i in range(num_pick):
            extended_data = np.append(data[i], 0)
            sorted_indices = np.argsort(extended_data)
            antirank_vector = np.empty(len(extended_data), dtype=int)
            for l, index in enumerate(sorted_indices):
                antirank_vector[index] = l + 1

            B1_i_f = antirank_vector[0]
            eta1_f = np.zeros(num_eigenvalues + 1)
            eta1_f[B1_i_f - 1] = 1
            Cn_f = np.sum((S1_f - S2_f + eta1_f - dj) ** 2 / (S2_f + dj))
            if Cn_f <= k:
                S1_f = np.zeros(num_eigenvalues + 1)
                S2_f = np.zeros(num_eigenvalues + 1)
            else:
                S1_f = (S1_f + eta1_f) * (Cn_f - k) / Cn_f
                S2_f = (S2_f + dj) * (Cn_f - k) / Cn_f
            yn_f = np.sum((S1_f - S2_f) ** 2 / S2_f) if np.all(S2_f != 0) else 0

            B1_i_l = antirank_vector[-1]
            eta1_l = np.zeros(num_eigenvalues + 1)
            eta1_l[B1_i_l - 1] = 1
            Cn_l = np.sum((S1_l - S2_l + eta1_l - dj) ** 2 / (S2_l + dj))
            if Cn_l <= k:
                S1_l = np.zeros(num_eigenvalues + 1)
                S2_l = np.zeros(num_eigenvalues + 1)
            else:
                S1_l = (S1_l + eta1_l) * (Cn_l - k) / Cn_l
                S2_l = (S2_l + dj) * (Cn_l - k) / Cn_l
            yn_l = np.sum((S1_l - S2_l) ** 2 / S2_l) if np.all(S2_l != 0) else 0

            if yn_f > h or yn_l > h:
                rl = i + 1
                break
        else:
            rl = num_pick
        if rl >= tau:
            sum_rl = sum_rl + rl
            valid_rl_count = valid_rl_count + 1
            rl_list.append(rl)
    arl = sum_rl / valid_rl_count if valid_rl_count > 0 else 0
    arl = arl - tau
    rl_array = np.array(rl_list)
    SDRL = np.std(rl_array) if len(rl_array) > 0 else 0
    SE = SDRL / np.sqrt(len(rl_array)) if len(rl_array) > 0 else 0
    return arl, SDRL, SE

arl0_path = r'LB_spectrum_IC.csv'
arl1_path = r'LB_spectrum_OC.csv'
arl, SDRL, SE = combined_CUSUM(17.441431879997253, 1.5, 10, 1000, 15,
                               arl0_path, arl1_path, 2000)