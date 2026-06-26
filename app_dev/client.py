import logging
import socket
from datetime import datetime
import time

class MLLPClient:
    START_BLOCK = b'\x0b'
    END_BLOCK = b'\x1c'
    CARRIAGE_RETURN = b'\x0d'
    
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.socket = None
        self.buffer = b""
    
    def connect(self):
        if self.socket:
            return
            
        retries = 5
        for attempt in range(retries):
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.settimeout(30)  # Increased timeout
                self.socket.connect((self.host, self.port))
                print(f"Connected to {self.host}:{self.port}")
                return
            except (socket.timeout, ConnectionRefusedError) as e:
                if self.socket:
                    self.socket.close()
                    self.socket = None
                if attempt < retries - 1:
                    time.sleep(2)  # Wait before retry
                else:
                    raise ConnectionError(f"Failed to connect: {e}")
    
    def close(self):
        if self.socket:
            try:
                self.socket.close()
            finally:
                self.socket = None
    
    def receive_message(self) -> bytes:
        if not self.socket:
            raise ConnectionError("Not connected")
            
        while True:
            try:
                if len(self.buffer) < 3:
                    chunk = self.socket.recv(1024)
                    if not chunk:
                        raise ConnectionError("Connection closed")
                    self.buffer += chunk
                
                start = self.buffer.find(self.START_BLOCK)
                if start == -1:
                    self.buffer = b""
                    continue
                
                if start > 0:
                    self.buffer = self.buffer[start:]
                
                end = self.buffer.find(self.END_BLOCK)
                if end == -1:
                    continue
                
                if end + 2 > len(self.buffer):
                    continue
                
                if self.buffer[end+1:end+2] != self.CARRIAGE_RETURN:
                    self.buffer = self.buffer[1:]
                    continue
                
                message = self.buffer[1:end]
                self.buffer = self.buffer[end+2:]
                return message
                
            except socket.timeout:
                continue  # Keep trying on timeout
            except Exception as e:
                raise ConnectionError(f"Error receiving message: {e}")
    
    def send_acknowledgment(self, is_accepted: bool = True):
        if not self.socket:
            raise ConnectionError("Not connected")
                
        try:
            # Create the acknowledgment message
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            ack_type = "AA" if is_accepted else "AR"
            
            # Create the HL7 message with exact format matching simulator_test.py
            hl7_message = f"MSH|^~\\&|||||{timestamp}||ACK|||2.5\rMSA|{ack_type}\r"
            
            # Add MLLP frame
            mllp_message = (
                self.START_BLOCK +
                hl7_message.encode('ascii') +
                self.END_BLOCK +
                self.CARRIAGE_RETURN
            )
            
            print(f"Raw acknowledgment message: {mllp_message}")
            print(f"Hex dump of message: {mllp_message.hex()}")
            self.socket.sendall(mllp_message)
                
        except Exception as e:
            logging.error(f"Failed to send acknowledgment: {e}")
            raise ConnectionError(f"Failed to send acknowledgment: {e}")
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()