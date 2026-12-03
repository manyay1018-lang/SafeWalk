import unittest

from backend.main import HealthSupportInput, health_support


class HealthSupportTests(unittest.TestCase):
    def test_support_is_non_diagnostic_and_crisis_guidance_has_real_services(self):
        result=health_support(HealthSupportInput(topic="crisis"))
        self.assertFalse(result["medical_diagnosis"])
        self.assertIn("112",result["message"])
        self.assertIn("14416",result["message"])
        self.assertTrue(result["sources"])

    def test_unknown_health_topic_is_rejected_by_schema(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            HealthSupportInput(topic="diagnose me")


if __name__=="__main__":
    unittest.main()
