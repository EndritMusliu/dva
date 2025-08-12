#!/usr/bin/env python3
import argparse, json, socket, threading, sys, os
from datetime import datetime

# Import your class exactly as defined
from dva_inference import DVAInference

def prediction_to_label(pred_int: int) -> str:
    # Your class returns 1 for attack, 0 for normal (as per your description)
    return "attack" if int(pred_int) == 1 else "normal"

def handle_client(conn, addr, dva: DVAInference, outfile: str):
    try:
        with conn, conn.makefile("r", encoding="utf-8", newline="\n") as f:
            for line in f:
                raw = line.rstrip("\r\n")
                if not raw:
                    continue
                try:
                    # Preprocess + predict
                    packet_arr = dva.preprocess_packet(raw)
                    result = dva.predict_single(packet_arr)
                    label = prediction_to_label(result["prediction"])

                    # Write required JSON line
                    rec = {"prediction": label, "packet": raw}
                    line_out = json.dumps(rec, ensure_ascii=False)
                    print(f"{datetime.utcnow().isoformat()}Z {addr[0]} -> {line_out}", flush=True)

                    if outfile:
                        with open(outfile, "a", encoding="utf-8") as fp:
                            fp.write(line_out + "\n")

                    # Optional ack (harmless if sender ignores)
                    try:
                        conn.sendall(b"OK\n")
                    except Exception:
                        pass

                except Exception as e:
                    # Log and continue with next line
                    print(f"[ERROR] processing packet from {addr}: {e}", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"[ERROR] connection {addr}: {e}", file=sys.stderr, flush=True)

def serve(host, port, dva: DVAInference, outfile: str):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(50)
        print(f"Receiver+DVA listening on {host}:{port}; writing to {outfile or 'stdout'}", flush=True)
        while True:
            conn, addr = srv.accept()
            print(f"Client connected: {addr}", flush=True)
            t = threading.Thread(target=handle_client, args=(conn, addr, dva, outfile), daemon=True)
            t.start()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=55000)
    ap.add_argument("--outfile", default="/home/admin/dva/dva_predictions.txt")
    ap.add_argument("--rf", required=True, help="Path to RF model (joblib)")
    ap.add_argument("--lgb", required=True, help="Path to LightGBM model (joblib)")
    ap.add_argument("--meta", required=True, help="Path to Meta model (joblib)")
    ap.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args()

    dva = DVAInference(rf_model_path=args.rf, lgb_model_path=args.lgb,
                       meta_model_path=args.meta, threshold=args.threshold)

    # Ensure output dir exists
    if args.outfile:
        os.makedirs(os.path.dirname(args.outfile), exist_ok=True)

    serve(args.host, args.port, dva, args.outfile)
