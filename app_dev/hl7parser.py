from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Dict, Any, List, Set
import logging

@dataclass
class HL7Message:
    """
    Represents an HL7 segment.
    """
    mrn: str
    message_type: str
    timestamp: datetime

@dataclass
class MessageType:
    """
    HL7 Message types we should parse and create separate message classes for : ADT(01): admissions, ADT(03): Discharge, ORU(01): Lab Results
    """
    ADT_ADMISSION = "ADT^A01"
    ADT_DISCHARGE = "ADT^A03"
    ORU_LAB_RESULTS = "ORU^R01"

@dataclass
class HL7MessageParser:
    """Class for parsed HL7 messages"""
    message_type: MessageType
    timestamp: datetime
    mrn: str

@dataclass
class ADTMessageParser(HL7Message):
    """Admission/Discharge/Transfer message parser class"""
    is_admission: bool

@dataclass
class ORUMessageParser(HL7Message):
    """Class for parsed ORU messages"""
    observation_date: datetime
    test_type: str
    test_value: float

class HL7Parser:
    """
    Parses HL7 messages and provides a unified interface for accessing the parsed data.
    """
    FIELD_SEPARATOR = "|"
    COMPONENT_SEPARATOR = "^"
    SUBCOMPONENT_SEPARATOR = "&"
    
    def __init__(self):
        """Initialize the parser and define the interface"""
        self.supported_types = {
            "ADT^A01": MessageType.ADT_ADMISSION,
            "ADT^A03": MessageType.ADT_DISCHARGE,
            "ORU^R01": MessageType.ORU_LAB_RESULTS,
        }
    
    def parse(self, message: bytes) -> Optional[HL7Message]:
        try:
            # Split into segments and remove empty ones
            segments = [s for s in message.decode('ascii').split('\r') if s]
            
            # Parse MSH segment
            msh = segments[0].split(self.FIELD_SEPARATOR)
            
            # Get message type (field 9)
            msg_type = f"{msh[8].split(self.COMPONENT_SEPARATOR)[0]}{self.COMPONENT_SEPARATOR}{msh[8].split(self.COMPONENT_SEPARATOR)[1]}"
            
            # Get timestamp (field 6)
            timestamp = datetime.strptime(msh[6], "%Y%m%d%H%M%S")
            
            # Get MRN from PID segment
            pid = next(s.split(self.FIELD_SEPARATOR) for s in segments if s.startswith('PID'))
            mrn = pid[3]
            
            # Parse based on message type
            if msg_type.startswith("ADT"):
                return self._parse_adt(msg_type, timestamp, mrn)
            elif msg_type == "ORU^R01":
                return self._parse_oru(segments, timestamp, mrn)
                
        except Exception as e:
            logging.error(f"Parse error: {e}")
            return None
    
    def _parse_segment(self, segment: str) -> List[str]:
        """Parse a segment and return the fields."""
        return segment.split(self.FIELD_SEPARATOR)

    def _parse_adt(self, msg_type: str, timestamp: datetime, mrn: str) -> ADTMessageParser:
        """Parse an ADT message and return the parsed data."""
        return ADTMessageParser(
            message_type=msg_type,
            timestamp=timestamp,
            mrn=mrn,
            is_admission=msg_type == MessageType.ADT_ADMISSION
        )

    def _parse_oru(self, segments: List[str], timestamp: datetime, mrn: str) -> ORUMessageParser:
        """Parse an ORU message and return the parsed data."""
        try:
            obr_segment = next(seg for seg in segments if seg.startswith("OBR"))
            obx_segment = next(seg for seg in segments if seg.startswith("OBX"))
            observation_date = datetime.strptime(self._parse_segment(obr_segment)[7], "%Y%m%d%H%M%S")
            test_type = self._parse_segment(obx_segment)[3]
            test_value = float(self._parse_segment(obx_segment)[5])
            return ORUMessageParser(
                mrn=mrn,
                message_type=MessageType.ORU_LAB_RESULTS,
                timestamp=timestamp,
                observation_date=observation_date,
                test_type=test_type,
                test_value=test_value
            )
        except Exception as e:
            logging.error("Error parsing ORU message")
            return None
        

# Example 
if __name__ == "__main__":
    parser = HL7Parser()
    #ADT message
    adt_message = (
        b'MSH|^~\\&|SIMULATION|SOUTH RIVERSIDE|||20240929062900||ADT^A01|||2.5\rPID|1||56391||AMELIA BOLTON||20050127|F\r',
    )
    result = parser.parse(adt_message)
    if result:
        print(f"Parsed ADT message: {result}")
    
    oru_message = (
        "MSH|^~\\&|SIM|RIVERSIDE|||202401201630||ORU^R01|||2.5\r"
        "PID|1||478237423\r"
        "OBR|1||||||202401202243\r"
        "OBX|1|SN|CREATININE||103.4"
    ).encode('ascii')
    
    result = parser.parse(oru_message)
    if result:
        print(f"Parsed ORU message: {result}")