import math
import os

import numpy as np
import pandas as pd
from numpy import cos, sin, arcsin, sqrt
from scipy import interpolate


from ruptures_calc.angles.angles import get_angles

STEP_MS = 100
class InvalidSpeedValues(Exception):
    pass

def interpolate_1d_data(x, y, new_x):
    f = interpolate.interp1d(x, y, kind='linear')
    data = f(new_x)
    # data = savgol_filter(data, 5, 1)

    # fs = 1.0 / np.mean(np.diff(new_x))  # Вычисляем fs по шагу по x
    # data = low_pass_filter(data, cutoff=0.005, fs=fs, order=4)

    return data

def interpolate_data(x, y, z, new_x):
    f = interpolate.interp1d(x, np.vstack((y, z)), kind='linear', axis=1)
    data = f(new_x)

    return data.T


def smooth_with_window(data, window_size=9, window_type='hann'):
    """
    Сглаживание одномерного сигнала с помощью окна Ханна или Хэмминга.
    
    data : array-like
        Входной сигнал (например, x или y координаты)
    window_size : int
        Длина окна (должна быть нечётной)
    window_type : str
        'hann' или 'hamming'
    """
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")

    if window_type == 'hann':
        window = np.hanning(window_size)
    elif window_type == 'hamming':
        window = np.hamming(window_size)
    else:
        raise ValueError("window_type must be 'hann' or 'hamming'")
    
    window /= window.sum()  # нормализация весов

    return np.convolve(data, window, mode='same')


class TripManeuverDataAggregator:

    def __init__(self, step_ms:int=1000):
        self.step_ms = step_ms

    def interpolate_df(self, df):
        start_dt = df.sort_values(by='datetime', ascending=True)['datetime'].iloc[0]
        end_dt = df.sort_values(by='datetime', ascending=True)['datetime'].iloc[-1]
        dts = df['datetime'].values.tolist()
        new_dts = list(
            range(start_dt // self.step_ms * self.step_ms + self.step_ms,
                  end_dt // self.step_ms * self.step_ms - self.step_ms,
                  self.step_ms)
        )
        new_df = pd.DataFrame()

        # interpolate speed
        data = df["speed"].values.tolist()
        new_data = interpolate_1d_data(dts, data, new_dts)
        new_df["speed"] = new_data

        # interpolate latitude and longitude
        data_lat = df["latitude"].values.tolist()
        data_lon = df["longitude"].values.tolist()
        new_data = interpolate_data(dts, data_lat, data_lon, new_dts)
        new_df[["latitude", "longitude"]] = new_data
    
        new_df['datetime'] = new_dts
        return new_df
    
    @staticmethod
    def dist(start_lat, start_lon, curr_lat, curr_lon):
        start_lat, start_lon, curr_lat, curr_lon = map(np.deg2rad, [start_lat, start_lon, curr_lat, curr_lon])
        # todo work only above the equator
        sign = 1
        if start_lat == curr_lat:
            sign = 1 if curr_lon > start_lon else -1
        if start_lon == curr_lon:
            sign = 1 if curr_lat > start_lat else -1

        dlon = curr_lon - start_lon
        dlat = curr_lat - start_lat
        a = sin(dlat / 2) ** 2 + cos(start_lat) * cos(curr_lat) * sin(dlon / 2) ** 2
        c = 2 * arcsin(sqrt(a))
        dist = 6367000 * c
        return sign * dist

    def transform(self, df):
        # Get only needed columns
        df = df[['latitude', 'longitude', 'speed', 'datetime']].sort_values(by='datetime')
        df.reset_index(inplace=True, drop=True)

        df = df[(df['latitude'] != 0.0) & (df['longitude'] != 0.0)]
        df.reset_index(inplace=True, drop=True)

        # Drop if df has only low speed data
        idxmin = (df[df['speed'] > 5]['speed']).index.min()
        idxmax = (df[df['speed'] > 5]['speed']).index.max()
        if math.isnan(idxmin) or math.isnan(idxmax):
            raise InvalidSpeedValues('No rows with speed more than 5')
        
        # TODO need it?
        df = df[idxmin:idxmax]

        df = df[df['speed'].astype('float') < 180.0]

        
        if df['speed'].mean() < 10.0:
            raise InvalidSpeedValues('Mean speed value is lower than 10')
        
        df = df.drop_duplicates(subset=['latitude', 'longitude'], keep='first')

        df.reset_index(inplace=True, drop=True)
        df = self.interpolate_df(df)

        # df['latitude'] = smooth_with_window(df['latitude'].values, 5)
        # df['longitude'] = smooth_with_window(df['longitude'].values, 5)

        df.reset_index(inplace=True, drop=True)
        df['speed'] = df['speed'].apply(lambda x: max(x, 0))

        start_lat, start_lon = df[['latitude', 'longitude']].iloc[0, :]
        coordinates = df[['latitude', 'longitude']].apply(
            lambda r: (self.dist(start_lat, start_lon, r['latitude'], start_lon),
                       self.dist(start_lat, start_lon, start_lat, r['longitude'])),
            result_type='expand',
            axis='columns'
        )
        coordinates.columns = ['y', 'x']
        # coordinates['z'] = [random.uniform(0.05, 0.2) for x in range(coordinates.shape[0])] # todo return
        coordinates['z'] = 0
        df = pd.concat([df, coordinates], axis=1, join="inner")
        # file_path = "/Users/vvshu/PycharmProjects/driver_project/resources/pipeline/pretransformed/data/maneuver_template/raw/5257-turn_left_1659018130487_extended.csv"
        # os.makedirs(os.path.dirname(file_path), exist_ok=True)
        # df.to_csv(file_path, index_label='index')

        coordinates_delta = df.join(
            df.shift(-1), how='left', rsuffix='-next'
        ).apply(
            lambda x: (x['x-next'] - x['x'], x['y-next'] - x['y'], x['z-next'] - x['z']),
            result_type='expand',
            axis='columns'
        )
        coordinates_delta.columns = ['dx', 'dy', 'dz']

        df = pd.concat([df, coordinates_delta], axis=1, join="inner")

        df["dt"] = df["datetime"].to_frame().join(df["datetime"].shift(-1), how='left', rsuffix='-next').apply(
            lambda r: (r['datetime-next'] - r['datetime']) / 1000,
            result_type='expand',
            axis='columns'
        )

        speeds = df[['dx', 'dy', 'dz', "dt"]].apply(
            lambda r: (r["dx"] / r["dt"], r["dy"] / r["dt"], r["dz"] / r["dt"]),
            result_type='expand',
            axis='columns'
        )

        speeds.columns = ['Vx', 'Vy', 'Vz']
        df = pd.concat([df, speeds], axis=1, join="inner")
        speeds_delta = speeds.join(
            speeds.shift(-1), how='left', rsuffix='-next'
        ).apply(
            lambda r: (r['Vx-next'] - r['Vx'], r['Vy-next'] - r['Vy'], r['Vz-next'] - r['Vz']),
            result_type='expand',
            axis='columns'
        )
        speeds_delta.columns = ['dVx', 'dVy', 'dVz']
        df = pd.concat([df, speeds_delta], axis=1, join="inner")

        df['ac_x'] = df.apply(lambda r: r["dVx"] / r["dt"], axis='columns')
        df['ac_y'] = df.apply(lambda r: r["dVy"] / r["dt"], axis='columns')
        df['ac_z'] = df.apply(lambda r: r["dVz"] / r["dt"] - 9.81, axis='columns')

        angles_df = pd.DataFrame(get_angles(df[["x", "y", "z"]].values.tolist()), columns=["dux", "duy", "duz"])

        df[["dux", "duy", "duz"]] = angles_df
        df['gr_x'] = df.apply(lambda r: r["dux"] / r["dt"], axis='columns')
        df['gr_y'] = df.apply(lambda r: r["duy"] / r["dt"], axis='columns')
        df['gr_z'] = df.apply(lambda r: r["duz"] / r["dt"], axis='columns')
        df['timestamp'] = df['datetime'].apply(lambda x: int(x) // 1000)

        df["speed in ms"] = df.apply(lambda r: r["speed"] * 1000 / 3600, axis='columns')
        df["sqrt(square of speeds components)"] = df.apply(
            lambda r: math.sqrt(r["dVx"] * r["dVx"] + r["dVy"] * r["dVy"] + r["dVz"] * r["dVz"]), axis='columns')

        df = df[['timestamp', 'datetime', 'ac_x', 'ac_y', 'ac_z', 'gr_x', 'gr_y', 'gr_z', 'speed', 'x', 'y', 'latitude',
                 'longitude']]
        df.dropna(inplace=True)
        return df
