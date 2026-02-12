import numpy as np


def sol_h_first_rank_cusum1(arl, e1, e2, hl, hu, M, num_eigenvalues, num_pick, k, tau, num_rl, file_path):
    for i in range(M):
        h = (hl + hu) / 2
        valid_rl_count = 0
        sum_rl = 0
        all_data = np.loadtxt(file_path, delimiter=',')
        a_values = np.mean(all_data, axis=0)
        b_values = np.std(all_data, axis=0)
        if all_data.ndim == 1:
            all_data = all_data.reshape(-1, 1)
        if all_data.shape[1] > num_eigenvalues:
            all_data = all_data[:, :num_eigenvalues]
        elif all_data.shape[1] < num_eigenvalues:
            print(f"Warning: The data file has only {all_data.shape[1]} columns, less than the specified {num_eigenvalues} columns")
            return 0, 0
        num_samples_original = all_data.shape[0]
        original_data_standardized = all_data.copy()
        for col in range(num_eigenvalues):
            original_data_standardized[:, col] = (original_data_standardized[:, col] - a_values[col]) / b_values[col]
        first_rank_counts = np.zeros(num_eigenvalues + 1)
        for row in range(num_samples_original):
            extended_row = np.append(original_data_standardized[row], 0)
            min_index = np.argmin(extended_row)
            first_rank_counts[min_index] += 1
        g = first_rank_counts / num_samples_original
        for run_idx in range(num_rl):
            np.random.seed(run_idx)
            first_rank_indices = np.random.choice(num_eigenvalues + 1, size=num_pick,
                p=g, replace=True)
            dj = np.ones(num_eigenvalues + 1) / (num_eigenvalues + 1)
            S1 = np.zeros(num_eigenvalues + 1)
            S2 = np.zeros(num_eigenvalues + 1)
            for sample_idx in range(num_pick):
                B1_i = first_rank_indices[sample_idx] + 1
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
                    rl = sample_idx + 1
                    break
            else:
                rl = num_pick
            if rl >= tau:
                sum_rl = sum_rl + rl
                valid_rl_count = valid_rl_count + 1
        ARL = sum_rl / valid_rl_count if valid_rl_count > 0 else 0
        if abs(ARL - arl) < e1:
            break
        else:
            if ARL > arl:
                hu = h
            if ARL < arl:
                hl = h
        if abs(hu - hl) < e2:
            break
    return h, ARL


h, ARL = sol_h_first_rank_cusum1(200, 0.1, 1e-4, 0, 500, 500, 15,
                                 2000, 1.5, 100, 3000, 'LB_spectrum_IC.csv')