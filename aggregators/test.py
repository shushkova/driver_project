import math
from datetime import datetime


def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Calculate the bearing between two points.
    """
    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - (math.sin(lat1) * math.cos(lat2) * math.cos(dlon))

    initial_bearing = math.atan2(x, y)
    initial_bearing = math.degrees(initial_bearing)
    compass_bearing = (initial_bearing + 360) % 360

    return compass_bearing


def calculate_angular_velocity(bearing1, bearing2, time_diff):
    """
    Calculate the angular velocity given two bearings and the time difference.
    """
    angle_diff = bearing2 - bearing1
    if angle_diff > 180:
        angle_diff -= 360
    elif angle_diff < -180:
        angle_diff += 360

    angular_velocity_z = angle_diff / time_diff
    return angular_velocity_z


def parse_timestamp(timestamp):
    """
    Parse the timestamp into a datetime object.
    """
    return datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")


def calculate_gyroscope_data(coordinates):
    """
    Calculate the angular velocity for each coordinate pair.
    """
    gyro_data = []

    for i in range(1, len(coordinates)):
        lat1, lon1, time1 = coordinates[i - 1]
        lat2, lon2, time2 = coordinates[i]

        bearing1 = calculate_bearing(lat1, lon1, lat1, lon1)
        bearing2 = calculate_bearing(lat1, lon1, lat2, lon2)

        time_diff = (parse_timestamp(time2) - parse_timestamp(time1)).total_seconds()

        angular_velocity_z = calculate_angular_velocity(bearing1, bearing2, time_diff)

        # Assuming zero angular velocity for x and y axes due to lack of data
        angular_velocity_x = 0
        angular_velocity_y = 0

        gyro_data.append((lat2, lon2, angular_velocity_x, angular_velocity_y, angular_velocity_z, time2))

    return gyro_data



if __name__ == '__main__':
    # Example usage:
    lat1, lon1 = 59.94786155, 30.25250051  # Point A
    lat2, lon2 = 59.94782239, 30.2526352 # Point B

    # Example coordinates with timestamps (Latitude, Longitude, Timestamp)
    coordinates = [
        (59.94786155, 30.25250051, "2024-05-20 12:00:00"),
        (59.94782239, 30.2526352, "2024-05-20 12:00:01"),
        # (37.7751, -122.4196, "2024-05-20 12:00:02")
    ]

    gyro_data = calculate_gyroscope_data(coordinates)

    for data in gyro_data:
        print(
            f"Latitude: {data[0]}, Longitude: {data[1]}, Angular Velocity X: {data[2]} deg/s, Angular Velocity Y: {data[3]} deg/s, Angular Velocity Z: {data[4]} deg/s, Timestamp: {data[5]}")
