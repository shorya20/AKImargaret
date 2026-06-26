import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import unittest
from datetime import datetime
from app_dev.hl7parser import HL7Message, MessageType, HL7MessageParser, ADTMessageParser, ORUMessageParser, HL7Parser


class TestHL7Parser(unittest.TestCase):
    """Test the HL7 Parser class"""
    def setUp(self):
        self.parser = HL7Parser()

        self.adt_admission = (
            "MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ADT^A01|||2.5\r"
            "PID|1||478237423||MARCUS HOLMES||19840203|F\r"
            "NK1|1|SUNNY BALWANI|PARTNER"
        ).encode("ascii")

        self.adt_discharge = (
            "MSH|^~\\&|SIM|RIVERSIDE|||202401221000||ADT^A03|||2.5\r"
            "PID|1||478237423"
        ).encode("ascii")

        self.oru_message = (
            "MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ORU^R01|||2.5\r"
            "PID|1||478237423\r"
            "OBR|1||||||20240120224300\r"  # Added 00 for seconds
            "OBX|1|SN|CREATININE||103.4"
        ).encode('ascii')

    def test_parse_adt_admission(self):
        """Test parsing an ADT admission message"""
        result = self.parser.parse(self.adt_admission)
        self.assertIsInstance(result, ADTMessageParser)
        self.assertEqual(result.message_type, MessageType.ADT_ADMISSION)
        self.assertEqual(result.mrn, "478237423")
        self.assertEqual(result.is_admission, True)
        self.assertEqual(result.timestamp, datetime(2024, 1, 20, 16, 30))
    
    def test_parse_adt_discharge(self):
        """Test parsing an ADT discharge message"""
        result = self.parser.parse(self.adt_discharge)
        self.assertIsInstance(result, ADTMessageParser)
        self.assertEqual(result.message_type, MessageType.ADT_DISCHARGE)
        self.assertEqual(result.mrn, "478237423")
        self.assertEqual(result.is_admission, False)
        self.assertEqual(result.timestamp, datetime(2024, 1, 22, 10, 0))

    def test_parse_oru(self):
        """Test parsing ORU^R01 (observation result) message"""
        result = self.parser.parse(self.oru_message)
        self.assertIsInstance(result, ORUMessageParser)
        self.assertEqual(result.message_type, MessageType.ORU_LAB_RESULTS)
        self.assertEqual(result.mrn, "478237423")
        self.assertEqual(result.timestamp, datetime(2024, 1, 20, 16, 30))
        self.assertEqual(result.observation_date, datetime(2024, 1, 20, 22, 43))
        self.assertEqual(result.test_type, "CREATININE")
        self.assertEqual(result.test_value, "103.4")
    
    def test_unsupported_message_type(self):
        """Test parsing an unsupported message type"""
        message = (
            "MSH|^~\\&|SIM|RIVERSIDE|||202401201630||XXX^X01|||2.5\r"
            "PID|1||478237423"
        ).encode("ascii")
        res = self.parser.parse(message)
        self.assertIsNone(res)
    
    def test_malformed_message(self):
        """Test handling of malformed messages"""
        test_cases = [
            b"Not an HL7 message",
            b"MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ADT^A01|||2.5",
            b"MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ADT^A01||||2.5\r",
            b"",
        ]
        for msg in test_cases:
            res = self.parser.parse(msg)
            self.assertIsNone(res, f"Parser should return None for malformed message: {msg}")
    
    
    def test_parse_segment(self):
        """Test segment parsing helper method"""
        segment = "PID|1||478237423||ELIZABETH HOLMES||19840203|F"
        fields = self.parser._parse_segment(segment)
        
        self.assertEqual(len(fields), 9)
        self.assertEqual(fields[3], "478237423")
        self.assertEqual(fields[5], "ELIZABETH HOLMES")

    def test_field_separators(self):
        """Test handling of HL7 field separators"""
        message = (
            "MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ORU^R01|||2.5\r"
            "PID|1||12345||\r"
            "OBR|1||||||202401202243\r"
            "OBX|1|SN|CREATININE||123.4^mg/dL|"  # Components in test value
        ).encode('ascii')
        
        result = self.parser.parse(message)
        self.assertIsInstance(result, ORUMessageParser)
        self.assertEqual(result.test_value, "123.4^mg/dL")

if __name__ == '__main__':
    unittest.main()