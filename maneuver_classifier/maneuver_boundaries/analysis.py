import ast
import itertools

import numpy as np
import pandas as pd

from common.constants import PROJECT_FOLDER
from pipeline_runner.runner import clear_data_by_10_quantile_by_maneuver, remove_outliers_median

if __name__ == '__main__':
    pd.set_option('display.max_columns', None)
    metrics_df = pd.read_csv(f'{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/rpt/metrics', index_col='index')
    metrics_df['segments_angles'] = metrics_df['segments_angles'].apply(ast.literal_eval)

    column = ['angel']
    metrics_df = clear_data_by_10_quantile_by_maneuver(metrics_df, column)


    print('quantile')
    res_df = metrics_df[['maneuver', 'angel']].groupby('maneuver').mean()
    res_df.columns = ['angel_avg']
    res_df['angel_min'] = metrics_df[['maneuver', 'angel']].groupby('maneuver').min()
    res_df['angel_max'] = metrics_df[['maneuver', 'angel']].groupby('maneuver').max()
    res_df['segments_angles'] = (metrics_df[['maneuver', 'segments_angles']]
                                  .groupby('maneuver')
                                  .apply(lambda data: np.concatenate(data['segments_angles'].to_list()), include_groups=False)
                                  )
    # res_df['segments_angeles'] = res_df['segments_angeles'].apply(lambda l: [el for el_l in l for el in el_l])

    res_df['segments_angles_min'] = res_df['segments_angles'].apply(lambda l: min(l))
    res_df['segments_angles_max'] = res_df['segments_angles'].apply(lambda l: max(l))
    print(res_df[['angel_avg', 'angel_min', 'angel_max', 'segments_angles_min', 'segments_angles_max']].head(n=10))
    res_df.to_csv(f'{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/rpt/metrics_quantile.csv', index_label='index')



    print('\n\n\nmedian')
    metrics_df = pd.read_csv(f'{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/rpt/metrics', index_col='index')
    metrics_df['segments_angles'] = metrics_df['segments_angles'].apply(ast.literal_eval)

    column = ['angel']
    metrics_df = remove_outliers_median(metrics_df, column)

    res_df = metrics_df[['maneuver', 'angel']].groupby('maneuver').mean()
    res_df.columns = ['angel_avg']
    res_df['angel_min'] = metrics_df[['maneuver', 'angel']].groupby('maneuver').min()
    res_df['angel_max'] = metrics_df[['maneuver', 'angel']].groupby('maneuver').max()
    res_df['segments_angles'] = (metrics_df[['maneuver', 'segments_angles']]
                                  .groupby('maneuver')
                                  .apply(lambda data: np.concatenate(data['segments_angles'].to_list()), include_groups=False)
                                  )
    # res_df['segments_angeles'] = res_df['segments_angeles'].apply(lambda l: [el for el_l in l for el in el_l])

    res_df['segments_angles_min'] = res_df['segments_angles'].apply(lambda l: min(l))
    res_df['segments_angles_max'] = res_df['segments_angles'].apply(lambda l: max(l))
    print(res_df[['angel_avg', 'angel_min', 'angel_max', 'segments_angles_min', 'segments_angles_max']].head(n=10))
    res_df.to_csv(f'{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/rpt/metrics_median.csv', index_label='index')
