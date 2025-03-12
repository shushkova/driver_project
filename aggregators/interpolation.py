import numpy as np
from scipy import interpolate
from scipy.signal import savgol_filter, butter, filtfilt

def low_pass_filter(data, cutoff=0.1, fs=1.0, order=3):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    data = low_pass_filter(data, cutoff=0.05, fs=0.1, order=3)
    return filtfilt(b, a, data)



def interpolate_data(x, y, new_x):
    f = interpolate.interp1d(x, y, kind='quadratic')
    data = f(new_x)
    # data = savgol_filter(data, 5, 1)

    # fs = 1.0 / np.mean(np.diff(new_x))  # Вычисляем fs по шагу по x
    # data = low_pass_filter(data, cutoff=0.005, fs=fs, order=4)

    return data


if __name__ == '__main__':
    data = [1, 4, 3, 2, 5]
    x = [1, 2, 3, 4, 5]

    print(savgol_filter(data, 3, 1))
