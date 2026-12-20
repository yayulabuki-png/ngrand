"""Read a PyTorch .pth (zip) checkpoint without torch. Prints tensor names/shapes/dtypes."""
import pickle, zipfile, sys, numpy as np, collections

DT = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "ByteStorage": np.uint8, "BoolStorage": np.bool_, "ComplexFloatStorage": np.complex64,
    "ComplexDoubleStorage": np.complex128,
}

class StorageType:
    def __init__(self, name): self.name = name

class Tensor:
    def __init__(self, arr): self.arr = arr

def load(path):
    z = zipfile.ZipFile(path)
    names = z.namelist()
    prefix = names[0].split("/")[0]
    store = {}

    def rebuild(storage, offset, size, stride, *a):
        arr, = [storage]
        flat = arr
        itemstride = tuple(stride)
        out = np.lib.stride_tricks.as_strided(
            flat[offset:], shape=tuple(size),
            strides=tuple(s * flat.itemsize for s in itemstride))
        return Tensor(np.array(out))

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2": return rebuild
            if name.endswith("Storage"): return StorageType(name)
            if (mod, name) == ("collections", "OrderedDict"): return collections.OrderedDict
            if name == "_rebuild_parameter": return lambda data, *a: data
            return super().find_class(mod, name)
        def persistent_load(self, pid):
            _, st, key, loc, numel = pid
            dt = DT[st.name]
            if key not in store:
                store[key] = np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=dt)
            return store[key]

    obj = U(z.open(f"{prefix}/data.pkl")).load()
    return collections.OrderedDict((k, v.arr) for k, v in obj.items())

if __name__ == "__main__":
    sd = load(sys.argv[1])
    for k, v in sd.items():
        print(f"{k:55s} {str(v.dtype):10s} {tuple(v.shape)}")
    print("total tensors", len(sd), "params", sum(v.size for v in sd.values()))
