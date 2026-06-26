import hl7
from datetime import datetime


def hl7_parser(hl7_message: str) -> dict:

    # Identify if PAS or LIMS
    message = hl7.parse(hl7_message)
    msh9 = str(message.segments('MSH')[0][9][0])    # Message type (PAS or LIMS)
    pid3 = int(str(message.segments('PID')[0][3]))  # Patient MRN

    # PAS admission
    if msh9 == "ADT^A01":
        # Patient birthday
        pid7 = str(message.segments('PID')[0][7])
        pid7 = datetime.strptime(pid7, '%Y%m%d')
        # Patient sex
        pid8 = 1 if str(message.segments('PID')[0][8])=='m' else 0
        return {'type': 'PAS', 'mrn': pid3, 'birthday': pid7, 'sex': pid8}

    # LIMS result
    elif msh9 == "ORU^R01":
        # Check if creatinine
        obx3 = str(message.segments('OBX')[0][3])
        if obx3 == "CREATININE":
            # Time of test
            obr7 = str(message.segments('OBR')[0][7])
            obr7 = datetime.strptime(obr7, '%Y%m%d%H%M%S')
            # Creatinine result
            obx5 = float(message.segments('OBX')[0][5][0])
            return {'type': 'LIMS', 'mrn': pid3, 'time': obr7, 'result': obx5}
        else:
            # Not creatinine, ignore
            return {'type': 'NON_CREAT', 'mrn': pid3}
    
    else:
        # Not ADT^01 or ORU^01, ignore
        return {'type': 'OTHERS', 'mrn': pid3}
