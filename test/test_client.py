import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

import time
import socket
import unittest
import threading
from app_dev.client import MLLPClient


class MockMLLPServer:
    def __init__(self, port):
        self.port = port
        self.socket = None
        self.client_socket = None
        self.running = False
        self.received_data = []
        self.thread = None  # Changed from server_thread to match the code
        
    def start(self):
        """Start mock server in a separate thread"""
        if self.socket:  # Don't create new socket if one exists
            return
            
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(('localhost', self.port))
        self.socket.listen(1)
        self.running = True
        
        def run():
            while self.running:
                try:
                    if self.client_socket is None:  # Only accept if no client
                        self.client_socket, _ = self.socket.accept()
                    if self.client_socket:
                        data = self.client_socket.recv(1024)
                        if not data:
                            self.client_socket.close()
                            self.client_socket = None
                        else:
                            self.received_data.append(data)
                except socket.timeout:
                    continue
                except Exception as e:
                    print(f"Server error: {e}")
                    break
                    
        self.socket.settimeout(0.1)
        self.thread = threading.Thread(target=run)
        self.thread.daemon = True
        self.thread.start()
        
    def stop(self):
        """Stop the mock server and cleanup resources"""
        self.running = False
        
        if self.client_socket:
            try:
                self.client_socket.shutdown(socket.SHUT_RDWR)
                self.client_socket.close()
            except:
                pass
            self.client_socket = None
            
        if self.socket:
            try:
                self.socket.close()
            except:
                pass
            self.socket = None
            
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1)
        
    def send_message(self, message: bytes):
        """Send an MLLP-framed message"""
        if self.client_socket:
            try:
                self.client_socket.sendall(message)
            except Exception as e:
                print(f"Error sending message: {e}")
            
    def get_received_data(self) -> list:
        """Get list of received messages"""
        return self.received_data.copy()

    def clear_received_data(self):
        """Clear the received data buffer"""
        self.received_data.clear()

class TestMLLPClient(unittest.TestCase):
    """Test cases for MLLPClient"""
    
    @classmethod
    def setUpClass(cls):
        cls.port = 8449  # Use different port than simulator
    
    def setUp(self):
        self.server = MockMLLPServer(self.port)
        self.server.start()
        time.sleep(0.1)  # Allow server to start with timeout
        
    def tearDown(self):
        if hasattr(self, 'server'):
            self.server.stop()
            time.sleep(0.1)
        
    def test_connect_disconnect(self):
        """Test basic connection and disconnection"""
        client = MLLPClient('localhost', self.port)
        try:
            client.connect()
            self.assertTrue(client.socket is not None)
        finally:
            client.close()
            self.assertTrue(client.socket is None)
        
    def test_receive_message(self):
        """Test receiving a message from server"""
        # Create test message with proper MLLP framing
        test_message = (
            b'\x0bMSH|^~\\&|TEST|TEST|||20240205||ADT^A01|||2.5\x1c\x0d'
        )
        
        with MLLPClient('localhost', self.port) as client:
            # Server sends message
            self.server.send_message(test_message)
            time.sleep(0.1)  # Allow message to be processed
            
            # Client should receive the message
            received = client.receive_message()
            self.assertEqual(
                received,
                b'MSH|^~\\&|TEST|TEST|||20240205||ADT^A01|||2.5'
            )


if __name__ == '__main__':
    unittest.main()