# test_smart_features.py

import numpy as np
from src.smart_feature_extractor import SmartFeatureExtractor
from adaptive_rmi_with_fallback import AdaptiveRMIWithFallback
import time

# Generate test data
keys = np.linspace(0, 1000000, 50000)
positions = np.arange(50000)

# Test 1: Feature extraction speed
print("="*70)
print("TEST 1: Feature Extraction Speed")
print("="*70)

extractor = SmartFeatureExtractor()

start = time.time()
for i in range(100):  # 100 segments
    seg_keys = keys[i*500:(i+1)*500]
    seg_pos = positions[i*500:(i+1)*500]
    features = extractor.extract_segment_features(seg_keys, seg_pos)
elapsed = time.time() - start

print(f"Extracted features for 100 segments: {elapsed:.3f}s")
print(f"Average per segment: {elapsed/100*1000:.2f}ms")
print(f"\nSample features:")
for name, value in features.items():
    print(f"  {name}: {value:.4f}")

# Test 2: Build with fallback
print("\n" + "="*70)
print("TEST 2: Adaptive RMI with Fallback")
print("="*70)

rmi = AdaptiveRMIWithFallback()
rmi.build(keys, positions, num_segments=100)

stats = rmi.get_statistics()
print(f"\nStatistics:")
for key, value in stats.items():
    print(f"  {key}: {value}")

# Test 3: Lookup
print("\n" + "="*70)
print("TEST 3: Lookup Speed")
print("="*70)

test_keys = keys[::100]  # Every 100th key
correct = 0

start = time.time()
for key in test_keys:
    pos, found = rmi.lookup(key)
    if found:
        correct += 1
elapsed = time.time() - start

print(f"Looked up {len(test_keys)} keys in {elapsed:.3f}s")
print(f"Average per lookup: {elapsed/len(test_keys)*1e6:.2f}μs")
print(f"Success rate: {correct/len(test_keys)*100:.1f}%")