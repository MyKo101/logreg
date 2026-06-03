import requests


TEST_DATA = {
    "Area": 87524,
    "MajorAxisLength": 442.2460114,
    "MinorAxisLength": 253.291155,
    "Eccentricity": 0.819738392,
    "ConvexArea": 90546,
    "Extent": 0.758650579,
    "Perimeter": 1184.04,
}

if __name__ == "__main__":
    url = "http://localhost:8000/predict"
    response = requests.get(url, json=TEST_DATA)
    print(response.json())