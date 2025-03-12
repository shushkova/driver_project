import os

import pandas as pd

import psycopg2


class ManeuverDataFetcher:
    def _conn(self):
        return psycopg2.connect(
            host="***REMOVED***",
            database="drive_safely",
            user="***REMOVED***",
            password="***REMOVED***",
            port=5438
        )


    def _fetch_event_datetimes(self):
        conn = self._conn()
        cursor = conn.cursor()

        params = pd.read_csv("/Users/vvshu/PycharmProjects/driver_project/resources/trash/rpt/maneuvers_full.csv")
        events = []
        for _, row in params.iterrows():
            query = f"""
                         select 
                                 pn.userid  
                         		, pn.latitude
                         		, pn.longitude
                         		, pn.datetime
                         		, pn.speed
                         		, pn.accelerometer_data
                         		, pn.gyroscope_data
                         	from public.pure_stat_event_new pn 
                         where pn.userid = {row['driver_id']} and
                         datetime >= ({row['maneuver_start']}) AND datetime <= ({row['maneuver_end']})  AND datetimestart = {row['trip_start']} 
                         ;

                     """

            cursor.execute(query)
            result = cursor.fetchall()
            pd.DataFrame(result,
                              columns=['userid', 'latitude', 'longitude', 'datetime', 'speed', 'accelerometer_data',
                                       'gyroscope_data']).to_csv(
            f"/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_templates/raw_data/"
            f"{row['trip_start']}_{row['maneuver_start']}_{row['maneuver_end']}_{row['maneuver_type']}_{row['driver_id']}.csv", index=False)
        return

    def _fetch_event_by_trip_start(self, driver_id, trip_start='1688657711443'):
        conn = self._conn()
        cursor = conn.cursor()
        query = f"""
                            select 
                                    pn.userid  
                                    , pn.latitude
                                    , pn.longitude
                                    , pn.datetime
                                    , pn.speed
                                    , pn.accelerometer_data
                                    , pn.gyroscope_data
                                from public.pure_stat_event_new pn 
                            where pn.userid = {driver_id} and datetimestart = {trip_start} --AND datetime <= ({trip_start} + 1200)
                            ;
                        """

        cursor.execute(query)
        result = cursor.fetchall()
        pd.DataFrame(result,
                     columns=['userid', 'latitude', 'longitude', 'datetime', 'speed', 'accelerometer_data',
                              'gyroscope_data']).to_csv(
            f"/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_classification/raw_data/"
            f"{trip_start}_{driver_id}.csv", index=False)
        return


if __name__ == '__main__':
    # ManeuverDataFetcher()._fetch_event_datetimes()
    # folder_path = '/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_templates/raw_data'
    # file_dict = {}
    #
    # for filename in os.listdir(folder_path):
    #     parts = filename.split("_")  # Разбиваем строку по "_"
    #
    #     time_start = parts[0]  # Первое число
    #     driver_id = parts[-1].split(".")[0]  # Последний элемент без .csv
    #
    #     file_dict[time_start] = driver_id

    # file_dict = {'1673173776891': 6047, '1673172380742': 6047, '1673172036105': 6047, '1656010159425': 6047, '1656010159425': 6047,
    #              '1656009789452': 6047, '1655054134310': 6047, '1654701808403': 6047, '1654699678313': 6047, '1654700600353': 6047}

    file_dict = {'1722152318930': 6688, '1722151603574': 6688, '1722150817661': 6688, '1722151633616': 6688, '1722150847691': 6688, '1722152348978': 6688, '1722151633616': 6688, '1722151633616': 6688,
                 '1657690477918': 6090, '1657683853367': 6090, '1657589032098': 6090,
                 '1685539665723': 6246, '1686871215802': 6246,
                  '1658762314517': 6105, '1658760638650': 6105,
                 '1682173461540': 6238
                 }

    for trip_start, driver_id in file_dict.items():
        print(trip_start, driver_id)
        ManeuverDataFetcher()._fetch_event_by_trip_start(driver_id=driver_id, trip_start=trip_start)
