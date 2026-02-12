import numpy as np
def AR1_CUSUM(h, k, tau, num_rl, num_eigenvalues, arl0_path, arl1_path, num_pick):
    valid_rl_count = 0
    sum_rl = 0
    rl_list = []
    arl0_data = np.loadtxt(arl0_path, delimiter=',')
    # 以下两行就是按arl0_path文件的列计算均值和标准差（axis=0表示按列统计）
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
        S1 = np.zeros(num_eigenvalues + 1)
        S2 = np.zeros(num_eigenvalues + 1)
        for i in range(num_pick):
            extended_data = np.append(data[i], 0)
            sorted_indices = np.argsort(extended_data)
            antirank_vector = np.empty(len(extended_data), dtype=int)
            for l, index in enumerate(sorted_indices):
                antirank_vector[index] = l + 1
            B1_i = antirank_vector[0]
            eta1 = np.zeros(num_eigenvalues + 1)
            eta1[B1_i - 1] = 1
            Cn = np.sum((S1 - S2 + eta1 - dj) ** 2 / (S2 + dj))
            if Cn <= k:
                S1 = np.zeros(num_eigenvalues + 1)
                S2 = np.zeros(num_eigenvalues + 1)
            else:
                S1 = (S1 + eta1) * (Cn - k) / Cn
                S2 = (S2 + dj) * (Cn - k) / Cn
            yn = np.sum((S1 - S2) ** 2 / S2) if np.all(S2 != 0) else 0
            if yn > h:
                rl = i + 1
                break
        else:
            rl = num_pick
        if rl >= tau:
            sum_rl = sum_rl + rl
            valid_rl_count = valid_rl_count + 1
            rl_list.append(rl)
    arl = sum_rl / valid_rl_count if valid_rl_count > 0 else 0
    arl = arl-tau
    rl_array = np.array(rl_list)
    SDRL = np.std(rl_array) if len(rl_array) > 0 else 0
    SE = SDRL / np.sqrt(len(rl_array)) if len(rl_array) > 0 else 0
    return arl, SDRL, SE

arl0_path = r'LB_spectrum_IC.csv'
arl1_path = r'LB_spectrum_OC_k=0.1.csv'
arl, SDRL, SE = AR1_CUSUM(17.13765561580658, 1.5, 100, 1000, 15,
                           arl0_path, arl1_path, 3000)