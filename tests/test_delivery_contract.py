"""Exercise real request validation and feature engineering without a registry."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

import app
from scripts import data_clean_utils as serving
from src.data import data_cleaning as training


ORDER = {
    "ID": "EXAMPLE", "Delivery_person_ID": "INDRES01DEL01",
    "Delivery_person_Age": "28", "Delivery_person_Ratings": "4.7",
    "Restaurant_latitude": 22.72, "Restaurant_longitude": 75.85,
    "Delivery_location_latitude": 22.74, "Delivery_location_longitude": 75.87,
    "Order_Date": "25-12-2025", "Time_Orderd": "00:05:00",
    "Time_Order_picked": "00:15:00", "Weatherconditions": "conditions Sunny",
    "Road_traffic_density": "Low", "Vehicle_condition": 1,
    "Type_of_order": "Meal", "Type_of_vehicle": "scooter",
    "multiple_deliveries": "0", "Festival": "No", "City": "Urban",
}


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(app, "load_pipeline")
        self.load = patcher.start()
        self.addCleanup(patcher.stop)
        self.load.return_value.predict.return_value = [22.5]
        self.client = TestClient(app.app)
        self.addCleanup(self.client.close)

    def test_hour_boundaries_match_training(self):
        hours = pd.Series([0, 6, 7, 12, 13, 17, 18, 20, 21, 23])
        expected = ["after_midnight", "morning", "afternoon", "evening", "night"]
        for transform in (training.time_of_day, serving.time_of_day):
            self.assertEqual(list(transform(hours)), [v for v in expected for _ in range(2)])

    def test_missing_csv_preserves_original_exception(self):

        with TemporaryDirectory() as folder, self.assertLogs(training.logger, level="ERROR"):
            with self.assertRaises(FileNotFoundError):
                training.load_data(Path(folder) / "missing.csv")

    def test_midnight_order_survives_cleaning(self):
        response = self.client.post("/predict", json=ORDER)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), 22.5)
        row = self.load.return_value.predict.call_args.args[0].iloc[0]
        self.assertEqual(row["pickup_time_minutes"], 10)
        self.assertEqual(row["order_time_of_day"], "after_midnight")
        self.assertEqual(row["traffic"], "low")
        self.assertNotIn("time_taken", row)

    def test_pickup_next_day(self):
        features = serving.perform_data_cleaning(pd.DataFrame([
            dict(ORDER, Time_Orderd="23:55:00", Time_Order_picked="00:05:00")
        ]))
        self.assertEqual(features.iloc[0]["pickup_time_minutes"], 10)

    def test_invalid_orders_never_reach_registry(self):
        for invalid in ({}, dict(ORDER, Restaurant_latitude=0),
                        dict(ORDER, Delivery_person_Age="invalid"),
                        dict(ORDER, Order_Date="no-date"), dict(ORDER, Delivery_person_Age="16")):
            with self.subTest(order=invalid):
                self.assertEqual(self.client.post("/predict", json=invalid).status_code, 422)
        self.load.assert_not_called()

    def test_home_does_not_load_artifacts(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
