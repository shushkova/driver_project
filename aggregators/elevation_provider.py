import requests
import urllib


class ElevationProvider:
    def get_elevation(self, latitude, longitude):
        pass


class EpqsElevationProvider(ElevationProvider):
    url = 'https://epqs.nationalmap.gov/v1/json'
    def get_elevation(self, latitude, longitude):
        params = {
            'x': longitude,
            'y': latitude,
            'units': 'Meters'
        }
        r = requests.get(self.url, headers={"accept": "application/json"}, params=params)
        print(r.status_code)
        print(r.content)
        return int(r.json()["value"])



# if __name__ == '__main__':
#     print(EpqsElevationProvider().get_elevation(59.938678,30.314474))
