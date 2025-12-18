#!/usr/bin/env python3
"""
Quick diagnostic script to verify camera setup and demo mode
Run: python3 test_camera_setup.py
"""

import cv2
import platform
import sys
import numpy as np

print("=" * 60)
print("НИКС Camera Setup Diagnostic")
print("=" * 60)

# 1. Check platform
PLATFORM = platform.system()
print(f"\n1. Platform Detection:")
print(f"   OS: {PLATFORM}")
if PLATFORM == "Darwin":
    print("   ✓ macOS detected - using AVFoundation optimizations")
else:
    print(f"   ✓ {PLATFORM} detected - using standard OpenCV")

# 2. Check OpenCV version
print(f"\n2. OpenCV Version:")
print(f"   Version: {cv2.__version__}")

# 3. Check available cameras
print(f"\n3. Available Cameras:")
available = []
for i in [0, 1, -1]:
    try:
        cap = cv2.VideoCapture(i)
        if PLATFORM == "Darwin":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
        
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"   ✓ Camera {i}: OK - {frame.shape}")
            available.append(i)
        else:
            print(f"   ✗ Camera {i}: No frame")
        cap.release()
    except Exception as e:
        print(f"   ✗ Camera {i}: Error - {e}")

if not available:
    print("\n   ⚠ No cameras detected - DEMO MODE will be used")
else:
    print(f"\n   ✓ Found {len(available)} working camera(s): {available}")

# 4. Check model files
print(f"\n4. Model Files:")
import os
prototxt = "models/MobileNetSSD_deploy.prototxt"
model = "models/MobileNetSSD_deploy.caffemodel"

if os.path.exists(prototxt):
    print(f"   ✓ {prototxt} ({os.path.getsize(prototxt)} bytes)")
else:
    print(f"   ✗ {prototxt} NOT FOUND")

if os.path.exists(model):
    print(f"   ✓ {model} ({os.path.getsize(model) / 1e6:.1f} MB)")
else:
    print(f"   ✗ {model} NOT FOUND")

# 5. Test demo frame generation
print(f"\n5. Demo Frame Generation:")
def generate_demo_frame(frame_num=0, width=640, height=480):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(height):
        frame[i, :] = [30 + int(20 * i / height), 40 + int(30 * i / height), 50]
    np.random.seed(frame_num % 100)
    num_people = min(2 + (frame_num // 50) % 4, 8)
    for i in range(num_people):
        x = np.random.randint(50, width - 100)
        y = np.random.randint(50, height - 150)
        w = np.random.randint(60, 120)
        h = np.random.randint(100, 200)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100 + i*30, 150, 200 - i*20), -1)
        cv2.circle(frame, (x + w//2, y - 20), 25, (120, 150, 180), -1)
    cv2.putText(frame, "DEMO MODE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return frame

try:
    frame = generate_demo_frame(0)
    print(f"   ✓ Demo frame generated: {frame.shape}")
    # Check that frame has content
    if np.sum(frame) > 0:
        print(f"   ✓ Frame has content (non-zero pixels)")
    else:
        print(f"   ✗ Frame is empty (all zeros)")
except Exception as e:
    print(f"   ✗ Error: {e}")

# 6. Summary and recommendations
print(f"\n6. Summary & Recommendations:")
print("-" * 60)

if available:
    print("✓ Real camera available - app will use live feed")
    print("  To test demo mode fallback, temporarily block camera access")
else:
    print("✓ No real camera - app will use DEMO_MODE")
    print("  To use real camera, check:")
    print("    1. System Preferences → Security & Privacy → Camera")
    print("    2. Ensure application has camera permission")
    print("    3. Verify no other app is using camera")

print("\n✓ Ready to start Flask app with: python3 app.py")
print("✓ Navigate to: http://localhost:5000")
print("✓ Monitor console for logs")

print("\n" + "=" * 60)
