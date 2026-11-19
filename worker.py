import sys
import zmq
import msgpack
from reconstruction import reconstruct_tree_from_sequences


def run_worker(worker_id: str, coordinator_port: int = 5555):
    """
    Independent OS process acting as a ZeroMQ DEALER worker.
    Receives MsgPack TASK payloads, builds a local distance matrix (pairwise deletion)
    and subtree (NJ or FastME), and returns a MsgPack RESULT payload.
    """
    context = zmq.Context()
    socket = context.socket(zmq.DEALER)
    
    # Set a unique identity so the Coordinator's ROUTER socket can address this worker
    socket.setsockopt_string(zmq.IDENTITY, worker_id)
    socket.connect(f"tcp://127.0.0.1:{coordinator_port}")
    
    print(f"[{worker_id}] Connected to Coordinator on tcp://127.0.0.1:{coordinator_port}")

    # Send a READY signal to let the Coordinator know this worker is online
    ready_msg = msgpack.packb({"type": "READY", "worker_id": worker_id}, use_bin_type=True)
    socket.send(ready_msg)

    while True:
        # Receive binary MsgPack payload from Coordinator
        packed_msg = socket.recv()
        message = msgpack.unpackb(packed_msg, raw=False)
        
        msg_type = message.get("type")
        
        if msg_type == "STOP":
            print(f"[{worker_id}] Received STOP signal. Shutting down.")
            break
            
        elif msg_type == "TASK":
            task_id = message["task_id"]
            sequences = message["sequences"]      # Dict[taxon_id, aligned_seq_str]
            algorithm = message["algorithm"]      # "NJ" or "FastME"
            distance_model = message.get("distance_model", "jc69")
            
            print(f"[{worker_id}] Processing Task {task_id}: {len(sequences)} taxa using {algorithm}...")
            
            try:
                newick_subtree, timings = reconstruct_tree_from_sequences(
                    sequences=sequences,
                    algorithm=algorithm,
                    distance_model=distance_model
                )
                
                result_payload = {
                    "type": "RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "SUCCESS",
                    "newick": newick_subtree,
                    "timings": timings
                }
            except Exception as e:
                result_payload = {
                    "type": "RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "ERROR",
                    "error": str(e)
                }
                
            # Send completed subtree back to Coordinator
            socket.send(msgpack.packb(result_payload, use_bin_type=True))

    socket.close()
    context.term()


if __name__ == "__main__":
    # Usage: python worker.py <worker_id> [port]
    w_id = sys.argv[1] if len(sys.argv) > 1 else "worker-1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 5555
    run_worker(w_id, port)