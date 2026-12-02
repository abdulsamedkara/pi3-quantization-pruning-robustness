"""Pi'de 'çalışıyor mu' denemesi (ölçüm DEĞİLDİR): ONNX Runtime ve LiteRT içe aktarma, küçük çıkarım."""
import sys
import time

import numpy as np

print("python", sys.version.split()[0])
import onnxruntime as ort

print("onnxruntime", ort.__version__, ort.get_available_providers())
so = ort.SessionOptions()
so.intra_op_num_threads = 1
x = np.random.RandomState(0).rand(1, 3, 32, 32).astype(np.float32)
sonuc = {}
for ad in ("fp32.onnx", "int8_ptq.onnx"):
    t0 = time.perf_counter()
    s = ort.InferenceSession(ad, so, providers=["CPUExecutionProvider"])
    yukleme = time.perf_counter() - t0
    giris = s.get_inputs()[0].name
    sure = []
    for _ in range(5):
        t = time.perf_counter()
        y = s.run(None, {giris: x})[0]
        sure.append((time.perf_counter() - t) * 1000)
    sonuc[ad] = y
    print(f"{ad}: yukleme {yukleme:.2f} s | cikti {y.shape} sonlu={bool(np.isfinite(y).all())} | "
          f"5 cagri (ms, OLCUM DEGIL): {[round(v, 1) for v in sure]}")
a, b = sonuc["fp32.onnx"], sonuc["int8_ptq.onnx"]
print("FP32 ve INT8 ayni sinifi mi seciyor (tek ornek):", int(a.argmax()) == int(b.argmax()))
try:
    from ai_edge_litert.interpreter import Interpreter
    print("ai_edge_litert Interpreter ice aktarildi:", Interpreter.__name__)
except Exception as e:  # noqa: BLE001
    print("LiteRT ice aktarma HATASI:", repr(e))
