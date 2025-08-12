import numpy as np
import pandas as pd
import joblib
import ast
from tqdm import tqdm


class DVAInference:
    def __init__(self, rf_model_path, lgb_model_path, meta_model_path, threshold=0.6):
        # Load trained models
        self.rf = joblib.load(rf_model_path)
        self.lgb = joblib.load(lgb_model_path)
        self.meta = joblib.load(meta_model_path)
        self.threshold = threshold

    def preprocess_packet(self, raw_value):
        """
        Processes the 'raw' column value exactly as in your training script:
        1. Extract hex string from byte literal (b'...')
        2. Pad/truncate to 1024 characters
        3. Convert to UTF-8 bytes
        4. Convert to uint8 numpy array
        """
        # Handle byte string format from CSV
        if isinstance(raw_value, str) and raw_value.startswith("b'"):
            # Convert string representation to actual bytes
            try:
                byte_data = ast.literal_eval(raw_value)
                hex_str = byte_data.decode('utf-8')
            except:
                # Fallback: extract hex between quotes
                hex_str = raw_value.split("'")[1]
        else:
            hex_str = str(raw_value)

        # Pad/truncate to exactly 1024 characters
        padded_hex = hex_str.ljust(1024, '0')[:1024]

        # Convert to UTF-8 bytes
        byte_repr = padded_hex.encode('utf-8')

        # Convert to uint8 array
        array = np.frombuffer(byte_repr, dtype=np.uint8)

        # Reshape to (1, 1024) for model input
        return array.reshape(1, -1)

    def _build_meta_features(self, rf_p, lgb_p):
        rf_pred = int(rf_p >= 0.5)
        lgb_pred = int(lgb_p >= 0.5)
        diff = abs(rf_p - lgb_p)
        avg = (rf_p + lgb_p) / 2
        max_conf = max(rf_p, lgb_p)
        agree = int(rf_pred == lgb_pred)
        #rf_conf = abs(rf_p - 0.5)  # NEW: 7th feature
        #lgb_conf = abs(lgb_p - 0.5)  # NEW: 8th feature
        return np.array([[rf_p, lgb_p, diff, avg, max_conf, agree]])

    def predict_single(self, packet):
        rf_p = self.rf.predict_proba(packet)[0, 1]
        lgb_p = self.lgb.predict_proba(packet)[0, 1]

        meta_input = self._build_meta_features(rf_p, lgb_p)
        meta_p = self.meta.predict_proba(meta_input)[0, 1]
        meta_conf = abs(meta_p - 0.5)

        if meta_conf >= self.threshold:
            final_prediction = int(meta_p >= 0.5)
            path = "meta"
        else:
            rf_conf = abs(rf_p - 0.5)
            lgb_conf = abs(lgb_p - 0.5)
            final_prediction = int(rf_p >= 0.5) if rf_conf > lgb_conf else int(lgb_p >= 0.5)
            path = "rf" if rf_conf > lgb_conf else "lgb"

        return {
            "prediction": final_prediction,
            "meta_probability": meta_p,
            "meta_confidence": meta_conf,
            "decision_path": path
        }

    def simulate_from_csv(self, csv_path):
        """Process CSV with byte literal format and count predictions"""
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} packets for simulation")

        attack_count = 0
        normal_count = 0
        decision_paths = {'meta': 0, 'rf': 0, 'lgb': 0}

        for i in tqdm(range(len(df)), desc="Processing packets"):
            raw_value = df.iloc[i]['raw']

            # Preprocess using same logic as training
            packet_array = self.preprocess_packet(raw_value)

            # Make prediction
            result = self.predict_single(packet_array)

            # Update counters
            if result['prediction'] == 1:
                attack_count += 1
            else:
                normal_count += 1

            decision_paths[result['decision_path']] += 1

        # Print final results
        print("\n" + "=" * 50)
        print("Prediction Summary:")
        print(f"Total Packets: {len(df)}")
        print(f"Normal Packets: {normal_count} ({normal_count / len(df) * 100:.2f}%)")
        print(f"Attack Packets: {attack_count} ({attack_count / len(df) * 100:.2f}%)")
        print("\nDecision Path Distribution:")
        print(f"Meta Model: {decision_paths['meta']} packets")
        print(f"Random Forest: {decision_paths['rf']} packets")
        print(f"LightGBM: {decision_paths['lgb']} packets")
        print("=" * 50)

        return {
            'normal': normal_count,
            'attack': attack_count,
            'decision_paths': decision_paths
        }